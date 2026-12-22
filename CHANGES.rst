3.3.0 (unreleased)
------------------

General
^^^^^^^

New Features
^^^^^^^^^^^^

Bug Fixes
^^^^^^^^^

API Changes
^^^^^^^^^^^


3.2.0 (2026-12-21)
------------------

General
^^^^^^^

- The minimum required Astropy is now 7.1. [#2625]

- The minimum required asdf is now 4.4. [#2539]

- The minimum required Bottleneck is now 1.5. [#2625]

- The minimum required gwcs is now 0.24. [#2625]

- The minimum required Rasterio is now 1.5. [#2625]

- The minimum required regions is now 0.11. [#2625]

- The minimum required tqdm is now 4.68. [#2625]

- ``packaging`` 25.0 or later is now a declared required dependency.
  Photutils already used it. [#2539, #2625]

- The tools that combine the mask of a ``numpy.ma.MaskedArray`` input
  with the input ``mask`` now do the same for an
  ``astropy.utils.masked.Masked`` input, including a masked
  ``Quantity``. Previously, most of them ignored the mask of a
  ``Masked`` input, ``fit_2dgaussian`` and ``fit_fwhm`` returned
  failed fits, and ``Ellipse``, ``IterativePSFPhotometry``, and
  ``EPSFStar`` raised an unrelated ``TypeError``. ``EPSFStar`` now
  raises a ``TypeError`` that says masked arrays are not supported.
  [#2628]

- The ``repr`` and ``str`` of Photutils objects now show NumPy
  numbers as plain numbers (e.g., ``5.0`` instead of
  ``np.float64(5.0)``), 1D arrays with at most 10 elements as lists,
  and other arrays by their shape without quotes (e.g., ``<array;
  shape=(5, 5)>``). Masked array elements are shown as ``--``.
  Functions, classes, and ufuncs are shown by their name,
  ``functools.partial`` objects by their function and arguments
  (e.g., ``partial(median, axis=0)``), and objects without their own
  ``repr`` (e.g., astropy fitters) by their class name instead of
  their memory address. A parameter attribute that is not set (e.g.,
  on a partially constructed aperture) is shown as ``<unset>``.
  [#2629]

- The ``repr`` of ``Segment``, ``SegmentationImage``,
  ``SourceCatalog``, ``ApertureStats``, and ``STDPSFGrid`` is now a
  single line (e.g., ``<SegmentationImage(shape=(300, 500),
  n_labels=91)>``) instead of a copy of the multiline ``str``. The
  ``str`` of ``SourceCatalog`` and ``ApertureStats`` now shows
  ``n_labels`` and ``n_positions`` instead of ``Length``, which a
  scalar instance does not have. [#2629]

- The ``repr`` of the ``photutils.profiles`` classes,
  ``CutoutImage``, and ``AperturePhotometry`` is now enclosed in angle
  brackets because it shows derived values or only some of the
  constructor arguments. The ``str`` of ``CutoutImage`` now also shows
  the position, the input shape, and the mode. [#2629]

- The ``repr`` of the aperture classes is no longer enclosed in angle
  brackets, because it shows the constructor arguments (e.g.,
  ``CircularAperture([10., 20.], r=3.0)``). The ``str`` header is now
  the public import path of the class in angle brackets (e.g.,
  ``<photutils.aperture.CircularAperture>``) instead of
  ``Aperture:``, and the polygon vertex offsets are formatted like the
  positions. [#2629]

- Added a ``repr`` to ``ApertureMask``, ``Ellipse``, ``EPSFBuilder``,
  ``EPSFStar``, ``EPSFStars``, ``LinkedEPSFStar``, and
  ``ShepardIDWInterpolator``. [#2629]

- The tool and configuration classes whose ``repr`` shows their
  constructor parameters (e.g., the source finders, background
  estimators, and PSF photometry classes) now also have a multiline
  ``str``, with one ``name: value`` line per parameter. The header of
  the multiline ``str`` is now the public import path of the class
  (e.g., ``<photutils.segmentation.SegmentationImage>``) instead of the
  path of the module that defines it. [#2629]

- The ``repr`` of ``MMMBackground`` no longer shows the fixed
  ``median_factor`` and ``mean_factor``, which are not parameters of
  its constructor. The ``repr`` and ``str`` of ``Background2D`` no
  longer show the default interpolator, because the ``interpolator``
  keyword is deprecated, and they show the unit of ``Quantity`` input
  data. [#2629]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added the ``PillAperture`` and ``SkyPillAperture`` classes, which
    define a pill-shaped aperture. A pill is the region within a fixed
    distance of a line segment, so it matches the shape of a trailed
    source. The apertures support the ``'exact'``,
    ``'center'``, and ``'subpixel'`` methods, batch photometry, and
    ASDF serialization. [#2596]

  - Added the ``PillAnnulus`` and ``SkyPillAnnulus`` classes, which
    define the ring between two pills that share one trail segment.
    The annulus has a constant thickness, so it can be used as a
    background annulus for a pill aperture. [#2596]

- ``photutils.background``

  - Added a ``make_morans_i_mask`` function to make a source
    mask from the Moran's I spatial autocorrelation statistic, and
    a ``make_morans_i_map`` function to calculate the map of the
    statistic. The mask does not require the background level or the
    background noise to be known, so it can be used as the ``mask``
    input to ``Background2D``. [#2545]

  - The ``filter_threshold`` input of ``Background2D`` can now be a
    ``Quantity``, which is converted to the units of the input data,
    as is a ``Quantity`` ``fill_value``. [#2620]

- ``photutils.isophote``

  - Improved the performance of the isophote fits. The
    ``'bilinear'`` and ``'nearest_neighbor'`` integrators now sample
    the whole elliptical path at once, the ``'mean'`` and ``'median'``
    integrators select the pixels of each sector at once, and masked
    images are no longer indexed pixel by pixel. The elliptical path
    is computed by a compiled function, and the sample used to measure
    the local gradient is no longer extracted twice.
    ``Ellipse.fit_image`` is about 5x to 9x faster, depending on the
    integration mode, and about 80x faster for masked images with the
    ``'bilinear'`` mode. [#2551, #2553]

  - Improved the performance and reduced the memory use of
    the fluxes and pixel counts inside the ellipse and the
    circle of each isophote (``total_flux_ellipse``,
    ``total_flux_circle``, ``n_pixels_ellipse``, and
    ``n_pixels_circle``). The pixels are no longer converted to polar
    coordinates, and they are summed in blocks of image rows. For large
    isophotes, the flux computation is about 9x faster and its memory
    use no longer grows with the isophote size. ``Ellipse.fit_image``
    is about 1.2x faster for typical images and about 3.5x faster for
    a fit to a semimajor axis length of 1900 pixels, where its peak
    memory drops from about 780 MB to 5 MB. [#2585]

  - Improved the performance of the ``'mean'`` and ``'median'``
    integration modes. The pixels of all of the sectors along the
    elliptical path are now selected at once instead of sector by
    sector. ``Ellipse.fit_image`` is about 2x faster with these
    modes, and the results are unchanged. [#2585]

  - The harmonic fits of the isophote fitter now use linear least
    squares instead of an iterative nonlinear fitter. The fitted
    harmonic coefficients and their covariance matrices are now
    exact, which slightly changes the fitted isophotes. [#2551]

  - The ellipse model kernel used to make isophote model images now
    releases the GIL, so models can be built in parallel threads.
    [#2551]

  - Added an ``Ellipse.measure_isophotes`` method to measure an image
    along a given set of ellipses without fitting, similar to the
    STSDAS ``ellipse`` task with an input ellipse table (``inellip``).
    The ellipses can be an ``IsophoteList`` fit to another image or
    user-defined ``EllipseGeometry`` objects. [#2558]

  - Added a ``max_center_shift`` keyword to ``Ellipse.fit_image``,
    ``Ellipse.fit_isophote``, and ``EllipseFitter.fit`` that limits
    how far the fitted ellipse centers can move from the input center.
    Unlike ``fix_center``, the center is still fitted within that
    distance. ``EllipseFitter.fit`` also has a new ``reference_center``
    keyword to set the position from which the shift is measured.
    [#2559]

  - The "No meaningful fit was possible" warning emitted by
    ``Ellipse.fit_image`` now includes the semimajor axis length and
    the stop code of the first isophote, the reason why it failed,
    and what to check. [#2560]

  - Added ``properties`` and ``default_columns`` attributes to
    ``IsophoteList``, like those of ``SourceCatalog``.
    ``IsophoteList.to_table`` now uses ``default_columns`` when
    ``columns`` is `None` (the new default). [#2568]

  - Added an ``IsophoteList.make_model_image`` method to make a model
    image from the isophotes. It replaces the ``build_ellipse_model``
    function. [#2568]

  - Added an ``IsophoteList.from_table`` method to create an
    ``IsophoteList`` from a table, the inverse of ``to_table``. The
    isophotes have no sample, but they can be used to make a model
    image or to measure an image with ``Ellipse.measure_isophotes``.
    [#2568]

  - Added a ``sigma_clip`` keyword to ``Ellipse.fit_image``,
    ``Ellipse.fit_isophote``, ``Ellipse.measure_isophotes``, and
    ``EllipseSample`` that takes an ``astropy.stats.SigmaClip``
    object, like the other Photutils tools. [#2575]

  - Added ``to_aperture`` methods to ``EllipseGeometry`` and
    ``Isophote`` that return the ellipse as an ``EllipticalAperture``,
    which can be used to plot the ellipse. [#2575]

  - Added a ``repr`` and ``str`` for ``EllipseGeometry``,
    ``EllipseSample``, and ``IsophoteList``, and a ``repr`` for
    ``Isophote``. [#2578]

- ``photutils.psf``

  - The ``extract_stars`` function now recognizes common alternative
    names for the pixel position columns, such as ``x_centroid``,
    ``x_fit``, ``x_center``, and ``x_peak``, so the output tables of
    the star finders and of the PSF photometry classes can be input
    directly. [#2566]

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now recognize
    the ``xcenter``, ``ycenter``, ``x_center``, and ``y_center``
    source position column names. [#2566]

  - Added a ``make_cutout_model`` method to ``GriddedPSFModel`` that
    returns a model for PSF photometry on a cutout of an image or on
    a detector subarray. [#2567]

  - Grouped fits in ``PSFPhotometry`` and ``IterativePSFPhotometry``
    now use the analytic Jacobian (``fit_deriv``) of the PSF model,
    if it has one, instead of the finite-difference Jacobian of the
    fitter. Fits of large groups are several times faster (~10x for a
    group of 20 sources). Grouped fits also no longer depend on the
    finite-difference step of the fitter, which degraded the fits at
    large detector coordinates with ``astropy`` versions before 7.2.3.
    [#2602]

  - The results tables of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` now have a ``position_err_covariance_xy``
    column with the covariance of the fitted x and y positions. [#2604]

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now accept a
    ``wcs`` keyword, which is also taken from the ``wcs`` attribute of
    an ``NDData`` input. The WCS must be a two-dimensional celestial
    WCS. If a WCS is input, the results table includes ``sky_position``,
    ``sky_position_lon_err``, ``sky_position_lat_err``, and
    ``sky_position_err_covariance_lon_lat`` columns with the sky
    positions of the fitted sources, their errors, and the covariance of
    the errors. [#2604]

- ``photutils.segmentation``

  - Added a ``segment_flux_area`` property to ``SourceCatalog``, the
    area of the unmasked pixels that are summed in ``segment_flux``.
    It is always measured from the mask of the catalog, unlike
    ``area``, which is the area in the ``detection_catalog`` when one
    is input. [#2591]

  - Added adaptive moments to ``SourceCatalog``, following the
    method of Bernstein & Jarvis (2002) and GalSim's
    ``FindAdaptiveMom``. The new properties are ``centroid_adaptive``,
    ``x_centroid_adaptive``, ``y_centroid_adaptive``,
    ``centroid_adaptive_err``, ``x_centroid_adaptive_err``,
    ``y_centroid_adaptive_err``, ``cutout_centroid_adaptive``,
    ``sky_centroid_adaptive``, ``sky_centroid_adaptive_err``,
    ``sky_centroid_adaptive_lon_err``, ``sky_centroid_adaptive_lat_err``,
    ``covariance_adaptive``, ``sigma_adaptive``,
    ``semimajor_axis_adaptive``, ``semiminor_axis_adaptive``,
    ``orientation_adaptive``, ``sky_orientation_adaptive``,
    ``e1_adaptive``, ``e2_adaptive``, ``flux_adaptive``,
    ``flux_adaptive_err``, ``rho4_adaptive``, ``adaptive_status``,
    ``masked_fraction_adaptive``, and ``n_iter_adaptive``. The
    moments are measured on the unconvolved data with an elliptical
    Gaussian weight, and ``flux_adaptive`` is a forced flux that
    uses the fit of the ``detection_catalog`` when one is input. The
    new ``make_adaptive_apertures`` and ``plot_adaptive_apertures``
    methods make and plot the elliptical apertures of the fitted
    Gaussians. The new ``adaptive_max_iter``, ``adaptive_max_shift``,
    and ``adaptive_max_moment`` keywords set the limits of the fit,
    which default to the GalSim values and are recorded in the catalog
    ``meta``. [#2593]

  - Added ``centroid_err_covariance``, ``centroid_err_covariance_xy``,
    ``sky_centroid_err_covariance``, and
    ``sky_centroid_err_covariance_lon_lat`` properties to
    ``SourceCatalog``, and the corresponding properties of the
    windowed, quadratic, and adaptive moments centroids. They are the
    pixel and sky error covariance matrices of the centroid positions
    and their off-diagonal covariance terms. [#2594]

  - Added a ``centroid`` keyword to the ``SourceCatalog``
    ``circular_photometry``, ``make_circular_apertures``, and
    ``plot_circular_apertures`` methods to center the circular
    apertures on the isophotal (default), windowed, quadratic, or
    adaptive moments centroid. [#2610]

  - Added an ``aperture_mask_method`` keyword to the ``SourceCatalog``
    ``circular_photometry`` and ``kron_photometry`` methods to use
    another treatment of neighboring sources for a single call. The
    apertures, including the Kron radius, are those of the catalog.
    [#2615]

- ``photutils.simulation``

  - Added a new ``photutils.simulation`` subpackage for making simulated
    images. It replaces the ``photutils.datasets`` tools and
    ``photutils.psf.make_psf_model_image``, and the optional arguments
    of its functions are keyword-only. [#2634]

  - ``make_model_image`` is replaced by ``make_image`` in
    ``photutils.simulation``. By default, it evaluates the model at the
    center of each pixel, so the model must give the flux in a pixel
    (e.g., an ePSF or a ``*PRF`` model). It has a new ``oversample``
    keyword to integrate other models over the pixels, which replaces
    the ``discretize_method`` and ``discretize_oversample`` keywords. It
    has no ``bbox_factor`` keyword, which had no effect for the
    Photutils PSF models. Use ``model_shape`` to set the size of the
    rendered sources. The ``params_map`` keyword is renamed to
    ``column_map``. [#2634]

  - Added a ``psf_model`` keyword to ``make_image`` to convolve extended
    sources, such as galaxies, with a PSF model that is integrated over
    the pixels. [#2634]

  - Added a ``SersicSource`` model to ``photutils.simulation``, a Sersic
    profile with a given total flux. [#2634]

  - ``make_noise_image`` is replaced by ``make_gaussian_noise`` in
    ``photutils.simulation``. It makes only Gaussian noise, requires
    ``sigma`` (the standard deviation, which was ``stddev``), and has a
    default ``mean`` of 0. ``sigma`` can be a 2D array, for noise that
    varies across the image. For Poisson noise, use
    ``apply_poisson_noise`` on an image of expected counts. [#2634]

  - The ``photutils.simulation`` version of ``apply_poisson_noise``
    returns an ``int64`` array for integer input, so that large counts
    no longer wrap around. It raises a ``TypeError`` for masked arrays
    and ``Quantity`` objects. [#2634]

  - The ``make_sources`` and ``make_random_image`` source positions have
    a border of the same width on both sides of each axis. The width is
    set by the ``border`` keyword, which was ``border_size``. The
    positions for a given seed differ by half a pixel from those of the
    deprecated functions. [#2634]

  - ``make_psf_model_image`` is replaced by ``make_random_image`` in
    ``photutils.simulation``. It works with any 2D model, not only PSF
    models. It takes the model parameters as a ``params`` dictionary,
    and it takes optional ``x_name`` and ``y_name`` keywords for models
    whose position parameters cannot be determined. It raises a
    ``ValueError`` for a ``params`` key that is not a parameter of the
    model or that names one of its position parameters, and for values
    outside of the bounds of the model parameter (e.g., a negative
    width). The deprecated version ignores such keywords and does not
    check the bounds. The new version also raises a ``ValueError`` if
    two keys are for the same model parameter. If ``model_shape`` is not
    given, the size of each source is set by its own parameters, so
    sources with random widths are no longer truncated. It has no
    ``progress_bar`` keyword. For a progress bar, use ``make_sources``
    and ``make_image``. [#2634]

  - The ``seed`` keyword of the ``photutils.datasets`` functions and
    ``make_psf_model_image`` is named ``rng`` in the
    ``photutils.simulation`` functions, as recommended by SPEC 7 of the
    Scientific Python project. [#2634]

  - The default ``rng`` of ``make_sources`` and ``make_random_image`` is
    `None`, so the sources are different in every call unless ``rng`` is
    given. The deprecated ``photutils.datasets.make_model_params`` and
    ``photutils.psf.make_psf_model_image`` have a default ``seed`` of 0.
    [#2634]

  - The default ``min_separation`` of ``make_sources`` and
    ``make_random_image`` is 0, so sources can overlap by chance. The
    default of the deprecated functions is 1 pixel. [#2634]

  - The source positions are in ``x`` and ``y`` columns in the tables
    made by the ``photutils.simulation`` functions, so the same table
    can be used with any model. ``make_sources`` has no ``x_name`` and
    ``y_name`` keywords. ``make_image`` and ``make_source_models`` also
    accept columns with the names of the model position parameters
    (e.g., ``x_0`` and ``y_0``) and raise a ``ValueError`` if a table
    has both. [#2634]

  - ``make_image`` takes the default ``x_name`` and ``y_name`` from the
    attributes of the model with those names, if it has them. Otherwise,
    they are ``x_0`` and ``y_0`` or ``x_mean`` and ``y_mean``. It also
    uses a ``flux`` column for the parameter named by the ``flux_name``
    attribute of the model if the model has no ``flux`` parameter. It
    raises a ``ValueError`` if the source positions have units or if
    ``x_name`` and ``y_name`` are the same. [#2634]

  - ``make_image`` raises a ``ValueError`` if a model parameter column
    has units that cannot be converted to those of the model parameter.
    Previously, those units were accepted and set the units of the
    image. [#2634]

  - ``make_image`` ignores a ``local_bkg`` column, as it does any other
    column that is not a model parameter, so the image contains only
    the sources. The deprecated ``make_model_image`` adds the values of
    that column around each source, which leaves steps in the image
    and no background between the sources. To simulate a background,
    add it to the image. The ``make_model_image`` and
    ``make_residual_image`` methods of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` with ``include_local_bkg=True`` are not
    changed. [#2634]

  - ``params_table_to_models`` is replaced by ``make_source_models`` in
    ``photutils.simulation``. It takes the model first,
    ``make_source_models(model, sources)``, in the same order as
    ``make_image``. It also uses a ``flux`` column for the parameter
    named by the ``flux_name`` attribute of the model, and it has a
    ``column_map`` keyword, as for ``make_image``, to use columns with
    other names than the model parameters. It raises a ``ValueError`` if
    a model parameter column has masked values, if it has units and the
    table is not a ``QTable``, or if its units cannot be converted to
    those of the model parameter. Previously, the masked values became
    0, the units were dropped, and units that cannot be converted were
    accepted. [#2634]

  - ``make_image`` skips sources whose bounding box does not have a
    positive size (e.g., because of a negative width) and issues a
    warning. It no longer truncates sources whose bounding box is not
    centered on the source position (e.g., an ``ImagePSF`` with an
    ``origin`` that is not its center). [#2634]

  - ``make_model_params`` is replaced by ``make_sources`` in
    ``photutils.simulation``. It takes the model parameters as a
    ``params`` dictionary instead of keyword arguments with ``(lower,
    upper)`` ranges, so a parameter name can never clash with a keyword
    of the function. Each value is a number, which is used for every
    source, a list or array with one number for each source, or a
    distribution to draw from, such as ``Uniform(lower, upper)``.
    [#2634]

  - ``make_sources`` makes random source positions only if the image
    ``shape`` is given, and ``shape`` is now an optional keyword
    argument after ``n_sources``, i.e., ``make_sources(n_sources,
    shape=shape)``. Without ``shape``, it makes only the parameters in
    ``params``, for example to use with positions from a catalog.
    [#2634]

  - Added ``Uniform``, ``LogUniform``, ``PowerLaw``, ``Normal`` (with
    optional truncation), and ``LogNormal`` distribution classes for
    drawing random source parameters with ``make_sources`` and
    ``make_random_image``. Any distribution with a ``sample`` method,
    such as the ``scipy.stats`` distributions, or an ``rvs`` method,
    such as the frozen ``scipy.stats`` distributions, can also be used.
    [#2634]

  - ``make_sources`` and ``make_random_image`` have a new ``density``
    keyword to place the sources with a given relative density instead
    of uniformly, e.g., for a star cluster. It can be a 2D array, a 2D
    astropy model, or a function of x and y. [#2634]

  - ``make_sources`` and ``make_random_image`` always make ``n_sources``
    sources. They raise a ``ValueError`` if the sources cannot be placed
    with the given ``min_separation``. The deprecated functions make
    fewer sources and issue a warning, even for some cases where all of
    them could be placed. [#2634]

  - Added ``make_galaxy_image`` to ``photutils.simulation`` to make an
    image of Sersic galaxies with power-law fluxes, sizes that grow with
    flux, and random ellipticities and orientations, convolved with an
    input PSF model. It returns the image, with no background or noise,
    and a table of the galaxies. [#2634]

  - Added ``make_galaxy_sources`` to ``photutils.simulation`` to make
    the table of galaxies used by ``make_galaxy_image``, with keywords
    to set the distribution of the fluxes and the positions. [#2634]

  - ``make_random_models_table`` has no ``photutils.simulation``
    version. Use ``make_sources`` instead, which can also draw the
    source positions and keep them apart. [#2634]

  - ``make_4gaussians_image`` and ``make_100gaussians_image`` have no
    ``photutils.simulation`` versions. Use ``make_galaxy_image`` for an
    image of many sources, or ``make_image`` with a table of source
    parameters for an image of a few sources with known parameters.
    [#2634]

  - The ``photutils.simulation`` versions of ``make_wcs`` and
    ``make_gwcs`` have new ``sky_center``, ``pixel_scale``, and
    ``position_angle`` keywords to set the reference position, pixel
    scale (an angle or an angle per pixel), and position angle of the +y
    axis (north through east). The default reference position is (RA,
    Dec) = (0, 0) degrees and the default position angle is 0 degrees
    (north along +y and east along -x), while the ``photutils.datasets``
    versions use (197.8925, -1.36555556) degrees and 60 degrees. The
    reference position is at the exact center of the image, while the
    ``photutils.datasets`` versions place it half a pixel lower along
    each axis. The ``galactic`` keyword is replaced by the frame of
    ``sky_center``, so a Galactic ``sky_center`` gives a Galactic WCS.
    [#2634]

- ``photutils.utils``

  - Added a ``pixel_to_sky_covariance`` function to convert the
    covariance matrices of pixel positions (e.g., from centroiding
    or PSF fitting) to the covariance matrices of the sky positions,
    ordered along the longitude and latitude directions of the
    celestial frame of the WCS, using the local WCS Jacobian at each
    position. [#2604]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Accessing an aperture parameter that is not set now raises an
    ``AttributeError`` instead of a ``KeyError``, so ``hasattr`` and
    ``getattr`` with a default work as expected. [#2629]

  - Fixed a race condition on free-threaded Python builds where the
    first parameter reassignments of an aperture class made from
    multiple threads at once could raise ``RuntimeError: dictionary
    changed size during iteration``. ``ApertureStats`` had the same
    issue. [#2526]

  - Fixed a bug where ``ApertureStats.copy`` and ``copy.deepcopy`` of
    an aperture, ``ApertureMask``, or ``AperturePhotometry`` object
    could raise ``RuntimeError: dictionary changed size during
    iteration`` when another thread accessed the properties of the
    same object at the same time. [#2526]

  - Fixed ``AperturePhotometry``, ``aperture_photometry``, and
    ``Aperture.area_overlap`` for ``numpy.ma.MaskedArray`` input. The
    mask of a ``MaskedArray`` input is now combined with the input
    ``mask``. Previously, only the aperture sums excluded its masked
    pixels. The errors, areas, and flags did not, and a fully masked
    aperture raised a ``MaskError``. [#2541]

  - Fixed the ``ApertureStats`` flags for ``numpy.ma.MaskedArray`` and
    ``astropy.utils.masked.Masked`` input. The mask of a masked array
    input is now combined with the input ``mask``, so the
    ``'masked_pixels'`` flag is set for its masked pixels. Previously,
    the other properties excluded the masked pixels, but the flags did
    not. Masked array input now also uses the faster batch code path.
    [#2628]

  - Fixed ``ApertureStats.sky_orientation`` so that it is NaN for a
    centroid outside the bounding box of a ``gwcs`` WCS, where
    ``sky_centroid`` is also NaN. [#2599]

- ``photutils.background``

  - Fixed ``Background2D`` to combine the ``mask`` of
    ``astropy.nddata.NDData`` (e.g., ``CCDData``) input with the input
    ``mask``, in the same way as the mask of a ``MaskedArray`` input.
    Previously, the ``NDData`` mask was ignored. [#2547]

  - Fixed ``Background2D`` so that a box with exactly
    ``exclude_percentile`` percent of its pixels masked is always
    included. Floating-point rounding excluded such boxes for some
    percentages (e.g., 41%). [#2547]

  - Fixed the indentation of the ``sigma_clip`` parameter description
    in the docstrings of the background and background RMS estimator
    classes on Python 3.12. [#2547]

  - Fixed ``Background2D`` giving slightly different results on
    different platforms when boxes are excluded. The values of the
    excluded boxes are now interpolated using all of the neighboring
    boxes that are at the same distance as the last nearest neighbor.
    [#2548]

  - Fixed ``Background2D`` ignoring the units of a ``Quantity``
    ``fill_value``. The ``fill_value`` is now converted to the units of
    the data. A ``fill_value`` that is not a real number or a scalar
    ``Quantity`` now raises a ``TypeError`` when the class is created.
    This includes ``None``, which previously filled the pixels with NaN
    (use ``np.nan`` instead). [#2620]

  - Fixed the background and background RMS estimator classes for
    integer masked array input without sigma clipping, which raised a
    ``TypeError``. The data are now converted to ``float64`` before
    the masked values are replaced by NaN. [#2628]

- ``photutils.datasets``

  - Fixed a ``ResourceWarning`` that was emitted when a remote dataset
    download from the astropy data server failed and the file was
    downloaded from the photutils-datasets repository instead. [#2557]

- ``photutils.detection``

  - Fixed a race condition on free-threaded Python builds where
    ``DAOStarFinder``, ``IRAFStarFinder``, and ``StarFinder`` could
    raise ``RuntimeError: dictionary changed size during iteration``
    when first called from multiple threads at once. [#2526]

  - Fixed ``DAOStarFinder``, ``IRAFStarFinder``, ``StarFinder``, and
    ``find_peaks`` for ``numpy.ma.MaskedArray`` input, which raised a
    ``TypeError`` with scipy 2.0. The mask of a ``MaskedArray`` input
    is now combined with the input ``mask``. Previously, the star
    finders ignored it. [#2536]

  - Fixed a race condition where the star finder catalog properties
    (e.g., ``roundness`` and ``mag``) could emit a ``RuntimeWarning``
    for a division by zero or a non-positive flux when computed from
    multiple threads at once on Python builds with the GIL. The
    warnings are now suppressed with ``numpy.errstate``, which is
    thread-safe, instead of ``warnings.catch_warnings``. [#2574]

  - ``find_peaks`` now masks infinite ``data`` values. Previously, only
    NaN values were masked, and an infinite value could be returned as
    a peak. An ``AstropyUserWarning`` is now emitted if any nonfinite
    ``data`` value is not already masked. [#2622]

  - Fixed ``find_peaks`` returning every pixel as a peak when the
    ``data`` are constant except at masked or nonfinite pixels. Such
    ``data`` are now treated as constant, so a ``NoDetectionsWarning``
    is emitted and ``None`` is returned. [#2640]

- ``photutils.isophote``

  - The isophote fits now follow the STSDAS ``ellipse`` task more
    closely, which changes the fitted isophotes slightly. This includes
    the convergence criterion, which scaled the harmonic fit rms by the
    mean sector area instead of its square root, the local gradient,
    which is now always measured from a sample at a 10% (or 20%) larger
    semimajor axis length, also in linear growth mode, the median of
    sectors with an even number of pixels, the sigma clipping, which
    removed all the points of a sample without any scatter, and the
    third and fourth harmonics, which are now fit to the residuals of
    the lower harmonic fits. The ``rms``, ``intensity_err``,
    ``pixel_stddev``, and ``gradient_err`` values now use the sample
    standard deviation (``ddof=1``). The ``'mean'`` and ``'median'``
    modes now fall back to the ``'bilinear'`` mode where the sampling
    annulus is narrower than 2 pixels, and a fit that converges with
    too many flagged data points has a stop code of 1. [#2549, #2553,
    #2577]

  - Fixed the isophote errors of the ``'bilinear'`` and
    ``'nearest_neighbor'`` integration modes, which were too small
    because data points that share image pixels were treated as
    independent. The ``intensity_err``, ``gradient_err``,
    ``gradient_rel_err``, geometry errors, and harmonic amplitude
    errors now take the shared pixels into account, assuming that the
    image pixels have independent noise of equal variance. This
    increases the errors of the default ``'bilinear'`` mode by about
    20%, and the geometry errors of ellipses smaller than a few pixels
    by up to several times. The gradient errors of small ellipses
    decrease, because the two ellipses that measure the gradient share
    pixels. The ``max_gradient_rel_err`` criterion of
    ``Ellipse.fit_image`` uses the new gradient error, so the outward
    growth of noisy images can stop at a semimajor axis length that is
    up to about 20% smaller. [#2641]

  - Fixed the errors of the third and fourth harmonic amplitudes of
    an isophote, which were too small because their residual variance
    did not count the coefficients of the lower harmonic fits. The
    increase is about 2% for the ``'bilinear'`` mode at 200 data
    points, about 5% for the ``'mean'`` and ``'median'`` modes, which
    have one data point per sector, and up to 10% for small ellipses.
    [#2641]

  - Fixed the sampling of the isophotes. The ``'bilinear'`` mode
    extrapolated the values before the first pixel center, and the
    ``'nearest_neighbor'`` mode sampled the wrong pixel for half of
    the points, which offset the fitted centers by about half a pixel,
    and skipped the last image row and column. Both modes sampled the
    start of the elliptical path twice and now cover the full ellipse
    once. The ``'mean'`` and ``'median'`` modes now have the correct
    sector areas near polar angles of 0 and pi, all the pixels of the
    last sector, and the correct sectors for a step larger than twice
    the semimajor axis length. The ``step`` and
    ``linear_growth`` keywords of ``Ellipse.fit_image`` and
    ``Ellipse.fit_isophote`` now define the sampling annulus, and a
    diverged isophote is now sampled along its reported ellipse.
    [#2543, #2553, #2564, #2577, #2578]

  - Fixed the growth and stopping of the isophotes in
    ``Ellipse.fit_image``. The ``max_gradient_rel_err`` criterion now
    stops the outward growth (or starts the noniterative mode) when two
    consecutive isophotes exceed it, instead of stopping the fit of a
    single isophote early, so the fits typically extend to larger
    semimajor axis lengths. The inward fits now start from the geometry
    of the first isophote, as in the STSDAS task. A failed inward
    isophote now takes the geometry of the adjacent isophote (stop code
    5) or is skipped (stop code 3) instead of ending the inward fits.
    An isophote with too many flagged data points (stop code 1) now
    stops the outward growth if it is the second isophote or, without
    ``max_sma``, an isophote extracted without fitting. The outward
    growth also stops at an isophote without valid data points, which
    was fit again forever or returned with a NaN intensity, and the
    first inward isophote is no longer smaller than ``min_sma``.
    [#2549, #2553, #2577]

  - Fixed the isophote fitter. The ellipticity divergence check never
    triggered, the image boundary check of the center used 1-based
    coordinates, an ellipticity correction that crossed zero was
    applied after the next sample had been extracted, the last
    corrected sample was returned instead of the best-fit one when the
    local gradient was not negative, and parameter corrections were
    computed from a positive gradient. A starting ellipticity of zero
    raised a ``ValueError``, a fixed ellipticity of zero was changed to
    0.05, a fixed orientation was rotated by 90 degrees when the
    ellipticity crossed zero, and ``EllipseFitter.fit`` could modify
    the geometry of its input sample. [#2549, #2553, #2564]

  - Fixed several exceptions and infinite loops: an ``IndexError`` in
    ``Ellipse.fit_image`` when the first isophote has no valid data
    points (it now warns and returns an empty ``IsophoteList``) or the
    central pixel is masked (its intensity is now NaN), an
    ``AttributeError`` when all the ellipse parameters are fixed
    (``fit_image`` now warns and returns an empty ``IsophoteList``, and
    ``fit_isophote`` extracts the isophote without fitting), a
    ``ZeroDivisionError`` in the ``'mean'`` and ``'median'`` modes, a
    ``MaskError`` in ``EllipseGeometry.find_center`` near the image
    edges, and an infinite loop for an ellipticity larger than 1.
    Sampling or fitting an ellipse with an ellipticity of 1 or larger
    or a nonfinite center now raises a ``ValueError``. [#2549, #2550,
    #2551, #2552]

  - Fixed several issues in ``IsophoteList.make_model_image``: the
    model isophotes swept through all angles for galaxies with an
    orientation near 0 or 180 degrees, model pixels with a value of
    zero were set to the ``fill_value``, the outermost isophote was
    omitted, an isophote with a nonfinite intensity gave NaN values,
    and with ``high_harmonics=True``, the sign of the harmonics was
    flipped where the gradient is positive and a harmonic that could
    not be computed gave NaN values. [#2549, #2550, #2564]

  - Fixed the handling of the inputs. ``Ellipse.fit_image`` modified the
    input ``EllipseGeometry``, so its ``fix_center``,
    ``fix_orientation``, ``fix_ellipticity``, and ``linear_growth``
    keywords persisted in later calls, and it ignored a
    ``linear_growth`` value that is not a Python ``bool``.
    ``EllipseSample`` replaced an ``x_center`` or ``y_center`` of zero,
    or both coordinates if only one was input, with the image center.
    ``EllipseSample.update`` cleared the fixed parameters of the
    geometry when ``fixed_parameters`` is ``None`` and could change an
    unmeasurable gradient when called again. [#2549, #2553]

  - Fixed ``EllipseGeometry.find_center``, which returned a center that
    was on average half a pixel too large in x and y, set the center to
    (0, 0) for a negative ``threshold`` if no position had a positive
    figure of merit, and emitted NumPy warnings for a flat image.
    [#2556]

  - Fixed ``IsophoteList.to_table``, which raised an ``AttributeError``
    for ``'main'`` or ``'all'`` in a list of column names (it now
    raises a ``ValueError``), rejected the column names of renamed
    properties, and emitted a deprecation warning for each isophote at
    the wrong location. The deprecated ``grad_rerror`` column name,
    which was removed by mistake in version 3.1.0, works again (with a
    deprecation warning) until version 4.0. [#2553, #2564]

  - Fixed the ``total_flux_ellipse``, ``total_flux_circle``,
    ``n_pixels_ellipse``, and ``n_pixels_circle`` values for an ellipse
    center with integer coordinates, the higher-order harmonic errors,
    which were NaN for an amplitude of exactly zero, and NumPy
    ``RuntimeWarning`` messages for isophotes with very few data points
    or neighboring infinities of opposite sign. [#2550, #2553, #2564]

  - Fixed the isophote fits for images with nonfinite (NaN or
    infinity) values, which propagated into the fitted intensities and
    could stop the fit early. Nonfinite values are now excluded, like
    masked pixels, and ``Ellipse`` emits a warning. [#2550]

  - Fixed ``Ellipse.fit_image`` often failing at the first isophote
    with the "No meaningful fit was possible" warning for low surface
    brightness galaxies. ``EllipseFitter.fit`` now keeps the gradient
    of the previous iteration as the reference when no meaningful
    gradient can be measured, as in the STSDAS task. This changes the
    fitted isophotes of noisy images, and an image without a
    detectable galaxy is now more likely to return isophotes that
    follow the noise. Unlike in the STSDAS task, a gradient that is
    shallower than a third of the reference is also accepted if its
    relative error is smaller than 20%. [#2560]

  - Fixed the isophote fitter oscillating between two orientations,
    without correcting the ellipticity, when the starting ellipticity
    is about half of the galaxy ellipticity (e.g., the default
    ``Ellipse`` geometry for galaxies with an ellipticity near 0.4).
    A correction that reverses the previous correction of the same
    parameter is now halved, so fewer isophotes end at the maximum
    number of iterations. [#2571]

  - The ``total_flux_ellipse`` and ``total_flux_circle`` attributes of
    an isophote whose ellipse or circle contains no valid (unmasked
    and finite) pixels are now 0 instead of a masked value. [#2585]

  - Pixels whose centers are exactly on the ellipse of an isophote are
    now always included in the ``total_flux_ellipse`` and
    ``n_pixels_ellipse`` attributes. Rounding errors in the polar
    coordinates previously excluded some of them, depending on the
    orientation. [#2585]

  - The geometry errors and the higher-order harmonics of an isophote
    with a zero gradient (e.g., in a flat image region) are now always
    NaN, without NumPy ``RuntimeWarning`` messages. They were infinite
    or NaN, depending on the warning filters. [#2624]

- ``photutils.profiles``

  - Fixed a bug where ``copy.deepcopy`` of a ``RadialProfile``,
    ``CurveOfGrowth``, ``EnsquaredCurveOfGrowth``, or
    ``EllipticalCurveOfGrowth`` object could raise ``RuntimeError:
    dictionary changed size during iteration`` when another thread
    accessed the properties of the same object at the same time.
    [#2526]

  - Fixed the profile classes for ``numpy.ma.MaskedArray`` input. The
    mask of a ``MaskedArray`` input is now combined with the input
    ``mask``. Previously, the masked pixels were included in the
    ``RadialProfile`` area, which biased its profile low, and in the
    ``RadialProfile`` ``data_radius`` and ``data_profile``. They were
    also included in the profile errors of all profile classes.
    [#2541]

- ``photutils.psf``

  - Fixed a bug where ``copy.deepcopy`` of an ``EPSFStar``,
    ``EPSFStars``, or ``SourceGroups`` object could raise
    ``RuntimeError: dictionary changed size during iteration`` when
    another thread accessed the properties of the same object at the
    same time. [#2526]

  - Fixed ``IterativePSFPhotometry`` with ``mode='all'`` and a
    ``local_bkg_estimator`` for data with units, which raised a
    ``UnitConversionError`` when a source was found in a later
    iteration. [#2520]

  - Fixed ``PSFPhotometry`` and ``IterativePSFPhotometry`` for an
    ``init_params`` table with masked ``local_bkg`` values. Masked
    values are now handled as NaN, so they are not subtracted and the
    sources are flagged. [#2520]

  - Fixed ``PSFPhotometry`` and ``IterativePSFPhotometry`` for
    ``numpy.ma.MaskedArray`` input, which raised an error. The mask of a
    ``MaskedArray`` input is now combined with the input ``mask``.
    [#2541]

  - Fixed ``extract_stars`` extracting a star whose position is masked
    in the input catalog at the value under the mask. Such a star is
    now skipped with a warning, like a star with a nonfinite position.
    [#2566]

  - Fixed the array conversion of an ``EPSFStar`` (e.g., with
    ``np.asarray``) to return the data without a copy unless a copy
    is requested or required, as it did before version 3.1.0. A
    conversion with ``copy=False`` now raises a ``ValueError`` if the
    input ``dtype`` requires a copy. [#2589]

  - Fixed the parameter errors of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` being too small for grouped sources with
    overlapping ``fit_shape`` regions. A pixel in the ``fit_shape``
    regions of more than one source of a group was used more than once
    in the fit. Each pixel is now used once, with the mean of the local
    backgrounds of those sources subtracted. A group with fewer unmasked
    pixels than fitted parameters is now flagged as having too few
    pixels. [#2600]

  - Fixed ``extract_stars`` using a nonboolean ``NDData`` mask as an
    index array, which masked the wrong cutout pixels (e.g., the first
    two rows of each cutout for an integer mask of zeros and ones). A
    nonboolean ``NDData`` mask now raises a ``TypeError``. [#2616]

  - Fixed the ``make_residual_image`` method of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` for ``astropy.utils.masked.Masked``
    input, which raised a ``TypeError``. The residual image is made
    from the data values, as for ``numpy.ma.MaskedArray`` input.
    [#2628]

  - Fixed the ``make_model_image`` and ``make_residual_image`` methods
    of ``PSFPhotometry`` and ``IterativePSFPhotometry``, which truncated
    the sources if ``psf_shape`` was not input and the bounding box of
    the PSF model was not centered on the source position (e.g., an
    ``ImagePSF`` with an ``origin`` that is not its center). [#2634]

- ``photutils.segmentation``

  - Fixed a race condition on free-threaded Python builds where
    ``SegmentationImage`` and ``SourceCatalog`` could raise
    ``RuntimeError: dictionary changed size during iteration`` when
    first used from multiple threads at once. [#2526]

  - Fixed a bug where ``SegmentationImage.copy`` and
    ``SourceCatalog.copy`` could raise ``RuntimeError: dictionary
    changed size during iteration`` when another thread accessed the
    properties of the same object at the same time. [#2526]

  - Fixed ``detect_sources`` and ``SourceFinder`` for
    ``numpy.ma.MaskedArray`` input, which raised a ``TypeError`` with
    scipy 2.0. The mask of a ``MaskedArray`` input is now combined with
    the input ``mask``. Previously, it was ignored. [#2536]

  - Fixed ``SourceCatalog`` for ``numpy.ma.MaskedArray`` ``data`` and
    ``convolved_data`` inputs, whose masks were ignored. They are now
    combined with the input ``mask``. [#2541]

  - Fixed a NumPy ``DeprecationWarning`` when a ``SegmentationImage``
    or ``Segment`` object is converted to an array (e.g., with
    ``np.array`` or by the ``matplotlib`` ``imshow`` function). Their
    ``__array__`` methods now accept the ``dtype`` and ``copy``
    keywords. [#2589]

  - Fixed the ``SourceCatalog`` ``make_circular_apertures``,
    ``plot_circular_apertures``, and ``make_cutouts`` methods when a
    ``detection_catalog`` is input. No aperture or cutout was made for
    a source that is completely masked in the catalog, even if it is
    not masked in the detection catalog. [#2591]

  - Fixed the ``SourceCatalog`` ``make_kron_apertures`` and
    ``plot_kron_apertures`` methods when both ``kron_params`` and
    a ``detection_catalog`` are input. No aperture was made for a
    source that is completely masked in the catalog, even if it is
    not masked in the detection catalog. [#2591]

  - Fixed the ``SourceCatalog`` ``gini`` property when a
    ``detection_catalog`` is input. The Gini coefficient of the
    detection catalog was returned. It is now measured from the
    ``data`` and ``mask`` of the catalog. [#2591]

  - Fixed the ``SourceCatalog`` sky centroid error properties (e.g.,
    ``sky_centroid_err``, ``sky_centroid_win_lon_err``) and
    ``sky_orientation`` so that they are NaN for a centroid outside the
    bounding box of a ``gwcs`` WCS, where the sky centroid is also NaN.
    [#2599]

  - Fixed the ``SourceCatalog`` ``plot_circular_apertures``,
    ``plot_kron_apertures``, and ``plot_adaptive_apertures`` methods so
    that they return the patches drawn on the axes. Previously, they
    returned copies that were not drawn, so changing a returned patch
    did not change the plot. [#2627]

- ``photutils.utils``

  - Fixed a bug where ``copy.deepcopy`` of a ``CutoutImage`` could
    raise ``RuntimeError: dictionary changed size during iteration``
    when another thread accessed the properties of the same object at
    the same time. [#2526]

  - Fixed ``ImageDepth`` for ``numpy.ma.MaskedArray`` input, which
    raised a ``MaskError`` or ignored its mask. The mask of a
    ``MaskedArray`` input is now combined with the input ``mask``.
    [#2541]

  - Fixed ``ShepardIDWInterpolator`` giving results that depended on
    the order of the data points and on the platform when data points
    were at the same distance as the last nearest neighbor (e.g., for
    data points on a regular grid). All of those data points are now
    used. [#2548]

  - Fixed the deprecation warning for passing optional arguments
    positionally so that it no longer names keyword-only arguments
    (e.g., the ``n_threads`` keyword of ``LocalBackground``) when too
    many positional arguments are input. [#2612]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - The ``ApertureStats`` ``eccentricity``, ``elongation``, and
    ``ellipticity`` properties now return plain arrays instead of
    dimensionless ``Quantity`` objects. Until version 4.0, the arrays
    still provide the ``value`` and ``unit`` attributes and the ``to``
    and ``to_value`` methods of a ``Quantity``, which now emit a
    deprecation warning. The ``to_table`` columns of these properties
    remain dimensionless ``Quantity`` columns until version 4.0.
    [#2591]

  - The ``ApertureStats`` ``moments`` and ``moments_central``
    properties are now NaN for an aperture with no unmasked pixels
    (e.g., a completely masked aperture). Previously, the raw moments
    and the zeroth central moment were zero. [#2591]

  - The ``ApertureStats`` ``error_sum_cutout`` property now returns a
    list of ``None`` values when ``error`` is not input. Previously,
    it returned an object array of ``None`` values, although it
    returns a list when ``error`` is input. [#2591]

  - The ``wcs`` input of ``aperture_photometry`` and of the ``to_sky``
    and ``to_pixel`` methods of the aperture classes is now validated
    before any other work. An object that is not a WCS raises a
    ``TypeError``, and a WCS that is not a two-dimensional celestial
    WCS (e.g., the WCS of a spectral cube) raises a ``ValueError``.
    Previously, such an input failed later with an unrelated error or
    gave invalid sky coordinates. The ``wcs`` attribute of an
    ``NDData`` input to ``aperture_photometry`` is validated in the
    same way. An invalid ``wcs`` keyword that is ignored because the
    data is an ``NDData`` object is deprecated instead. It now emits a
    ``PhotutilsDeprecationWarning`` and will raise an error in version
    4.0. [#2603, #2614, #2621]

  - A ``wcs`` input of ``ApertureStats`` or ``AperturePhotometry`` that
    is not a two-dimensional celestial WCS (e.g., the WCS of a spectral
    cube) is deprecated, as is such a ``wcs`` attribute of an
    ``NDData`` input. It now emits a ``PhotutilsDeprecationWarning``
    and is ignored, so the sky-based results are ``None``. It will
    raise an error in version 4.0. If a sky aperture is input, such an
    input instead raises an error, because it is needed to convert the
    aperture to pixels. To measure data whose WCS is not celestial
    (e.g., a long-slit spectrum), input ``wcs=None`` or set the
    ``wcs`` attribute of the ``NDData`` object to ``None``. [#2603,
    #2614, #2621]

  - ``ApertureMask.get_values`` now raises a ``TypeError`` if ``mask``
    is not a boolean array. Previously, it raised an unrelated NumPy
    error. A nonboolean ``mask`` input to ``aperture_photometry``,
    ``AperturePhotometry``, and the ``do_photometry`` and
    ``area_overlap`` aperture methods now also raises a ``TypeError``
    for ``MaskedArray`` data. Previously, it was converted to a boolean
    array. [#2616]

  - A non-integer ``subpixels``, ``n_threads``, or ``ddof`` input
    (e.g., a bool or a float) of ``aperture_photometry``,
    ``AperturePhotometry``, ``ApertureStats``, and the aperture
    ``to_mask``, ``do_photometry``, and ``area_overlap`` methods now
    raises a ``TypeError``. Previously, it raised a ``ValueError``.
    [#2617]

  - A non-integer ``n_vertices`` input of the aperture ``to_polygon``
    methods and of ``PolygonAperture.from_regular_polygon`` and
    ``SkyPolygonAperture.from_regular_polygon`` now raises a
    ``TypeError``. Previously, a float was truncated to an integer
    (e.g., ``n_vertices=4.5`` gave four vertices). A ``radius`` of
    ``PolygonAperture.from_regular_polygon`` that is not a real number
    (e.g., a bool) now raises a ``TypeError``. [#2617]

  - The ``origin`` keyword of the aperture and ``BoundingBox``
    ``plot`` methods must now contain exactly two finite real numbers.
    Otherwise, a ``ValueError`` or ``TypeError`` is raised. Previously,
    an invalid ``origin`` raised an unclear error or was silently
    accepted. [#2627]

- ``photutils.asdf``

  - The ASDF converters, extension, schemas, and manifests moved to the
    new ``photutils.asdf`` subpackage. The ``photutils.converters``
    and ``photutils.extension`` modules are deprecated and will be
    removed in version 4.0. Use ``photutils.asdf.converters`` and
    ``photutils.asdf.extension`` instead. The ASDF tags and schema URIs
    are unchanged, so existing ASDF files remain readable. [#2540]

- ``photutils.background``

  - ``make_morans_i_map`` and ``make_morans_i_mask`` now raise a
    ``TypeError`` if ``mask`` is not a boolean array. They and
    ``Background2D`` also raise a ``TypeError`` if the mask of an
    ``NDData`` input is not a boolean array. Previously, a nonboolean
    mask was converted to a boolean array. [#2616]

  - A non-integer ``n_threads`` input of ``Background2D`` and
    ``LocalBackground``, and a non-integer ``patch_size`` or
    ``opening_iterations`` input of ``make_morans_i_map`` and
    ``make_morans_i_mask``, now raises a ``TypeError``. An ``n_sigma``
    or ``percent`` input of ``make_morans_i_mask`` that is not a real
    number also raises a ``TypeError``. Previously, these inputs raised
    a ``ValueError``. [#2617]

  - The ``inner_radius`` and ``outer_radius`` inputs of
    ``LocalBackground`` and the ``exclude_percentile`` input of
    ``Background2D`` now raise a ``ValueError`` if they are NaN or
    infinite and a ``TypeError`` if they are not real numbers.
    Previously, these inputs were accepted. [#2617]

  - The ``median_factor`` and ``mean_factor`` inputs of
    ``ModeEstimatorBackground`` must now be nonnegative finite numbers,
    and the ``c`` input of ``BiweightLocationBackground`` and
    ``BiweightScaleBackgroundRMS`` must now be a positive finite
    number. The ``filter_threshold`` input of ``Background2D`` must
    now be a real number that is not NaN. Previously, NaN or negative
    values were accepted and could give NaN backgrounds, and a NaN
    ``filter_threshold`` disabled the filtering. [#2618]

  - A ``sigma_clip`` input of ``Background2D`` that is a callable
    but not an astropy ``SigmaClip`` instance is deprecated and will
    raise a ``TypeError`` in version 4.0. A ``sigma_clip`` input that
    is not callable now raises a ``TypeError`` that names
    ``sigma_clip``. Previously, it raised an unrelated ``TypeError``
    (e.g., ``'float' object is not callable``). [#2618]

  - A non-integer ``box_size`` or ``filter_size`` input of
    ``Background2D`` (e.g., a float or a bool) now raises a
    ``TypeError``. Previously, it raised a ``ValueError``. [#2617]

  - The warning that ``Background2D`` emits for nonfinite ``data``
    values now reads "Input data contains nonfinite values (NaN or inf)
    that were automatically masked.", the same wording as the other
    tools. [#2619]

  - With ``masked=True``, the background and background RMS estimator
    classes now return an array result for ``Quantity`` input as an
    ``astropy.utils.masked.Masked`` ``Quantity``, and a scalar result
    as a ``Quantity``. Previously, they returned a ``MaskedArray``
    without the unit in both cases. [#2628]

- ``photutils.centroids``

  - ``centroid_com``, ``centroid_symmetry``, ``centroid_quadratic``,
    ``CentroidQuadratic``, ``centroid_1dg``, ``centroid_2dg``, and
    ``centroid_sources`` now raise a ``TypeError`` if ``mask`` is not a
    boolean array. Previously, a nonboolean mask raised an unrelated
    NumPy error or, in ``centroid_sources``, was converted to a boolean
    array. [#2616]

  - A ``radius`` input of ``centroid_symmetry`` that is a bool now
    raises a ``TypeError``. Previously, ``True`` was used as a radius
    of 1. [#2617]

  - A non-integer ``fit_boxsize`` or ``search_boxsize`` input of
    ``centroid_quadratic`` and ``CentroidQuadratic``, or ``box_size``
    input of ``centroid_sources``, now raises a ``TypeError``.
    Previously, it raised a ``ValueError``. [#2617]

  - The warning that the centroid functions emit for nonfinite ``data``
    values now reads "Input data contains nonfinite values (NaN or inf)
    that were automatically masked.", the same wording as the other
    tools. [#2619]

  - ``centroid_1dg`` and ``centroid_2dg`` now emit a separate
    ``AstropyUserWarning`` that names ``error`` if any nonfinite
    ``error`` value is not already masked. These values were already
    masked without a warning. [#2619]

- ``photutils.datasets``

  - ``make_model_image`` now adds the mean of the ``local_bkg`` values
    of the sources where their ``model_shape`` regions overlap.
    Previously, the ``local_bkg`` value of every overlapping source was
    added, so the background was counted more than once. [#2601]

  - ``make_model_image`` now renders a source that has a nonfinite
    ``local_bkg`` value without a local background. Previously, the
    source was skipped. [#2601]

  - A non-integer ``n_sources`` input of ``make_model_params`` and
    ``make_random_models_table`` now raises a ``TypeError``. [#2617]

  - A non-integer ``shape``, ``border_size``, or ``model_shape`` input
    of ``make_model_params`` and ``make_model_image`` now raises a
    ``TypeError``. Previously, it raised a ``ValueError``. [#2617]

  - The ``photutils.datasets`` subpackage is deprecated and will be
    removed in version 4.0. For the functions that make simulated data,
    use their replacements in ``photutils.simulation`` instead.
    ``make_model_image`` is replaced by ``make_image``,
    ``make_model_params`` and ``make_random_models_table`` by
    ``make_sources``, ``params_table_to_models`` by
    ``make_source_models``, ``make_noise_image`` by
    ``make_gaussian_noise`` and ``apply_poisson_noise``,
    ``make_100gaussians_image`` by ``make_galaxy_image``, and
    ``make_4gaussians_image`` by ``make_image`` with a table of source
    parameters. The other functions keep their names. Their optional
    arguments are keyword-only. The ``load_*`` functions and
    ``get_path`` have no replacement and keep their existing
    deprecation. [#2634]

- ``photutils.detection``

  - The ``wcs`` input of ``find_peaks`` is now validated before the
    peaks are found. An object that is not a WCS raises a ``TypeError``,
    and a WCS that is not a two-dimensional celestial WCS (e.g., the WCS
    of a spectral cube) raises a ``ValueError``. Previously, such an
    input failed after the peaks were found or with an unrelated error.
    [#2603]

  - ``find_peaks``, ``DAOStarFinder``, ``IRAFStarFinder``, and
    ``StarFinder`` now raise a ``TypeError`` if ``mask`` is not a
    boolean array. Previously, a nonboolean mask was converted to a
    boolean array. [#2616]

  - A non-integer ``n_peaks`` input of ``find_peaks``, ``n_brightest``
    input of ``DAOStarFinder``, ``IRAFStarFinder``, and ``StarFinder``,
    and ``min_n_pixels`` input of ``IRAFStarFinder`` now raises a
    ``TypeError``. This includes a float with an integral value (e.g.,
    ``2.0``) and ``numpy.True_``, which were previously accepted.
    Previously, other non-integer values raised a ``ValueError``.
    [#2617]

  - The ``box_size`` input of ``find_peaks`` must now be one or two
    positive integers. Previously, a nonpositive or bool ``box_size``
    disabled the local maximum filter, so every pixel above the
    threshold was returned as a peak, and a float was truncated. A
    non-integer ``box_size`` or ``border_width`` now raises a
    ``TypeError``. Previously, a non-integer ``border_width`` raised a
    ``ValueError``. [#2617]

  - The ``fwhm``, ``ratio``, ``sigma_radius``, and ``min_separation``
    inputs of ``DAOStarFinder`` and ``IRAFStarFinder``, and the
    ``min_separation`` input of ``StarFinder`` and ``find_peaks``, now
    raise a ``ValueError`` if they are NaN or infinite and a
    ``TypeError`` if they are not real numbers. Previously, a NaN
    ``fwhm`` was accepted and no sources were found. [#2617]

  - ``find_peaks`` now raises a ``ValueError`` if ``data`` is not 2D.
    Previously, it raised an unrelated error (e.g., a
    ``RuntimeError`` from ``scipy.ndimage.maximum_filter``). [#2618]

  - The ``border_width`` keyword of ``find_peaks`` is deprecated and
    renamed to ``border``. [#2633]

- ``photutils.isophote``

  - The ``maxgerr`` and ``going_inwards`` keywords of
    ``EllipseFitter.fit`` and ``Ellipse.fit_isophote`` are deprecated
    and will be removed in version 4.0. They have no effect. The
    ``max_gradient_rel_err`` criterion is applied by
    ``Ellipse.fit_image``. [#2549]

  - The ``threshold`` keyword and the ``set_threshold`` method of
    ``Ellipse`` are deprecated and will be removed in version 4.0.
    They have no effect because ``Ellipse`` does not run the object
    centerer. Use ``EllipseGeometry.find_center`` instead. [#2550]

  - ``Ellipse`` and ``EllipseSample`` now raise a ``TypeError`` for a
    ``Quantity`` image and a ``ValueError`` for an image that is not
    2D. [#2550]

  - ``Ellipse`` and ``EllipseSample`` now accept an array-like image,
    such as a nested list. [#2550]

  - The ``build_ellipse_model`` function is deprecated and will be
    removed in version 4.0. Use ``IsophoteList.make_model_image``
    instead. Its ``fill`` argument is now the keyword-only
    ``fill_value`` argument. [#2568]

  - The ``EllipseFitter`` class, the ``first_and_second_harmonic_function``,
    ``fit_first_and_second_harmonics``, and ``fit_upper_harmonic``
    functions, the ``Isophote.fix_geometry`` method, and the
    comparison operators of ``Isophote`` are deprecated and will be
    removed in version 4.0. Use ``Ellipse.fit_isophote`` instead of
    ``EllipseFitter``, and compare the ``sma`` values instead of the
    isophotes. The harmonic functions and ``fix_geometry`` have no
    public replacement. The ``BILINEAR``, ``NEAREST_NEIGHBOR``,
    ``MEAN``, ``MEDIAN``, and ``INTEGRATORS`` constants of
    ``photutils.isophote.integrator`` are deprecated and will be
    removed in version 4.0. Pass the integration mode as a string, such
    as ``'bilinear'``, instead. These constants are no longer in the
    ``__all__`` of the integrator module, so
    ``from photutils.isophote import *`` no longer provides them.
    [#2568]

  - ``IsophoteList.make_model_image`` now raises a ``ValueError`` if the
    input isophote list contains fewer than 4 isophotes with a finite
    intensity or is not sorted by strictly increasing semimajor axis
    length. [#2550]

  - Comparing an ``Isophote`` with an object without an ``sma``
    attribute now returns ``False`` for ``==`` and raises a
    ``TypeError`` for the ordering operators, instead of raising an
    ``AttributeError``. [#2550]

  - ``Ellipse`` and ``EllipseSample`` now raise a ``ValueError`` for an
    invalid ``integration_mode`` instead of a ``KeyError`` when the
    image is sampled. [#2564]

  - The ``n_iter``, ``n_data``, ``n_discarded``, and ``stop_code``
    properties of ``IsophoteList`` now return integer arrays, and
    ``valid`` returns a boolean array. Previously, they returned float
    arrays. [#2550, #2587]

  - Failed isophote fits now emit an ``AstropyUserWarning`` instead of
    an ``astropy`` log warning. [#2550]

  - ``Ellipse.fit_image`` now raises a ``ValueError`` if the starting
    semimajor axis length is not positive. An ``sma_start`` of zero was
    previously ignored. Also, ``max_sma`` and ``max_iterative_sma``
    values of zero are now used instead of being treated as `None`.
    [#2550]

  - ``Ellipse.fit_image`` and ``Ellipse.fit_isophote`` now raise a
    ``ValueError`` if ``step`` is not positive. Previously,
    ``fit_image`` never returned. [#2553]

  - The ``step`` keyword of ``Ellipse.fit_image`` and
    ``Ellipse.fit_isophote`` now sets the elliptical annulus used
    to sample the image and the radius where the local gradient is
    measured, as well as the growth of the semimajor axis length.
    Previously, the keyword set only the growth, and the annulus and
    the gradient radius were set by the ``step`` of the input
    ``EllipseGeometry``. Fits whose ``step`` keyword differs from the
    ``step`` of the geometry are therefore changed. With the default
    ``step=None``, a nondefault geometry ``step`` now also sets the
    growth. [#2553]

  - The default of the ``linear_growth`` keyword of
    ``Ellipse.fit_isophote`` is now `None`, which uses the
    ``linear_growth`` attribute of the starting geometry, as in
    ``Ellipse.fit_image``. [#2553]

  - The columns of the tables returned by ``IsophoteList.to_table``
    and ``Isophote.to_table`` now always have a numerical data type.
    Values that are not defined (e.g., the gradient error of the
    central pixel) are NaN. Previously, such columns had an object
    data type with `None` values. [#2553]

  - The ``tflux_e``, ``tflux_c``, ``npix_e``, and ``npix_c``
    attributes of ``Isophote`` and ``IsophoteList`` and the
    corresponding ``IsophoteList.to_table`` columns were renamed to
    ``total_flux_ellipse``, ``total_flux_circle``, ``n_pixels_ellipse``,
    and ``n_pixels_circle``. The old names are deprecated and will be
    removed in version 4.0. [#2568]

  - The ``intens``, ``int_err``, ``eps``, ``ellip_err``, ``grad``,
    ``pix_stddev``, ``sarea``, and ``n_flag`` attributes of
    ``Isophote`` and ``IsophoteList`` were renamed to ``intensity``,
    ``intensity_err``, ``ellipticity``, ``ellipticity_err``,
    ``gradient``, ``pixel_stddev``, ``sector_area``, and
    ``n_discarded``. The ``IsophoteList.to_table`` columns now have the
    same names as the attributes, so the ``intens_err`` column was
    renamed to ``intensity_err``. The old names are deprecated and
    will be removed in version 4.0. [#2568, #2587]

  - The internal ``CentralEllipseSample``, ``CentralEllipseFitter``,
    and ``CentralPixel`` classes were removed. The central pixel is
    now a regular ``Isophote`` with ``sma`` of zero. ``Isophote`` has
    a new ``geometry`` attribute. [#2568]

  - The numeric attributes of ``Isophote`` that could not be computed
    are now NaN instead of `None`. This applies to the gradient
    errors, the higher-order harmonics and their errors, and the
    values that are not defined for the central pixel. Code that
    tests these values with ``is None`` must use ``numpy.isnan``
    instead. [#2568]

  - The ``eps`` and ``pa`` keywords and attributes of
    ``EllipseGeometry`` were renamed to ``ellipticity`` and
    ``orientation``. The old names are deprecated and will be removed
    in version 4.0. The ``orientation`` keyword and attribute of
    ``EllipseGeometry`` and the ``orientation`` keyword of
    ``EllipseSample`` require an angular ``Quantity`` and raise a
    ``TypeError`` for a number without units. The deprecated ``pa``
    and ``position_angle`` keywords and the deprecated ``pa``
    attribute accept a number in radians. [#2568]

  - Passing the orientation of ``EllipseGeometry`` as a positional
    number without units is deprecated and will be removed in version
    4.0. The number is interpreted as radians. Pass an angular
    ``Quantity`` instead. [#2568]

  - The ``pa`` and ``pa_err`` attributes of ``Isophote`` and
    ``IsophoteList`` and the corresponding ``IsophoteList.to_table``
    columns were renamed to ``orientation`` and ``orientation_err``.
    These attributes and the ``orientation`` attribute of
    ``EllipseGeometry`` are ``Quantity`` values in degrees, like the
    columns. The deprecated ``pa`` and ``pa_err`` attributes, including
    ``EllipseGeometry.pa``, still return floats in radians. They will
    be removed in version 4.0. [#2568]

  - The ``x0`` and ``y0`` keywords and attributes of
    ``EllipseGeometry``, the ``x0`` and ``y0`` keywords of
    ``EllipseSample``, and the ``x0``, ``y0``, ``x0_err``, and
    ``y0_err`` attributes of ``Isophote`` and ``IsophoteList`` and the
    corresponding ``IsophoteList.to_table`` columns were renamed to
    ``x_center``, ``y_center``, ``x_center_err``, and
    ``y_center_err``. The old names are deprecated and will be removed
    in version 4.0. [#2584]

  - ``EllipseGeometry`` now describes only the ellipse. Its fit
    settings, the ``astep``, ``linear_growth``, ``fix_center``,
    ``fix_pa``, and ``fix_eps`` keywords and the ``astep``,
    ``linear_growth``, and ``fix`` attributes, are deprecated and will
    be removed in version 4.0. Use the ``step``, ``linear_growth``,
    ``fix_center``, ``fix_orientation``, and ``fix_ellipticity``
    keywords of ``Ellipse.fit_image`` and ``Ellipse.fit_isophote``
    instead. Until then, the fit methods use the deprecated settings
    of the input geometry when the corresponding keywords are not set.
    ``Ellipse.fit_isophote`` has new ``fix_center``,
    ``fix_orientation``, and ``fix_ellipticity`` keywords, and
    ``Ellipse.measure_isophotes`` has new ``step`` and
    ``linear_growth`` keywords. The ``step`` and ``linear_growth``
    keywords of ``EllipseSample`` now default to `None` and also apply
    when a ``geometry`` is input. Previously, they were ignored for an
    input geometry. ``Isophote`` has new read-only ``step`` and
    ``linear_growth`` attributes, which give the sampling settings
    used for the isophote. [#2584]

  - The center columns of the default ``IsophoteList.to_table``
    columns (``x_center``, ``x_center_err``, ``y_center``, and
    ``y_center_err``) now come after the orientation columns and
    before the gradient columns, as in the STSDAS ``ellipse`` task
    and the ``properties`` attribute. Code that reads the table
    columns by position must be updated. [#2584]

  - The ``initialize_sector_geometry``, ``polar_angle_sector_limits``,
    ``bounding_ellipses``, ``update_sma``, and ``reset_sma`` methods
    and the ``sector_angular_width``, ``initial_polar_angle``,
    and ``initial_polar_radius`` attributes of ``EllipseGeometry`` are
    deprecated and will be removed in version 4.0. They were internal
    to the fitter. [#2568]

  - The ``astep``, ``eps``, ``position_angle``, and ``integrmode``
    keywords of ``EllipseSample`` are deprecated and will be removed
    in version 4.0. Use ``step``, ``ellipticity``, ``orientation``,
    and ``integration_mode`` instead. The ``integrmode`` attribute is
    renamed the same way. The ``mean``, ``actual_points``, and
    ``total_points`` attributes are deprecated in favor of
    ``intensity``, ``n_valid``, and ``n_total``. The ``values``
    attribute is deprecated in favor of the new ``angles``, ``radii``,
    and ``intensities`` attributes. The ``fixed_parameters`` keyword of
    ``EllipseSample.update`` is deprecated. [#2568]

  - The keywords of ``Ellipse.fit_image``, ``Ellipse.fit_isophote``,
    and ``EllipseFitter.fit`` were renamed. The ``sma0``, ``minsma``,
    ``maxsma``, ``conver``, ``minit``, ``maxit``, ``fflag``,
    ``maxgerr``, ``integrmode``, ``linear``, ``maxrit``, ``fix_pa``,
    and ``fix_eps`` keywords are now ``sma_start``, ``min_sma``,
    ``max_sma``, ``convergence``, ``miniters``, ``maxiters``,
    ``min_valid_fraction``, ``max_gradient_rel_err``,
    ``integration_mode``, ``linear_growth``, ``max_iterative_sma``,
    ``fix_orientation``, and ``fix_ellipticity``. Each method accepts
    only the keywords it already had. The ``maxgerr`` keyword is
    renamed only for ``Ellipse.fit_image``. For
    ``Ellipse.fit_isophote`` and ``EllipseFitter.fit``, it remains a
    deprecated keyword with no effect. The old names are deprecated
    and will be removed in version 4.0. [#2568]

  - ``IsophoteList.get_names`` is deprecated in favor of the new
    ``properties`` attribute. The ``'main'`` and ``'all'`` values of
    the ``columns`` keyword of ``IsophoteList.to_table`` are deprecated
    in favor of ``columns=None`` and ``columns=isolist.properties``.
    They will be removed in version 4.0. [#2568]

  - The ``sclip`` and ``n_clip`` keywords of ``Ellipse.fit_image``,
    ``Ellipse.fit_isophote``, and ``EllipseSample`` and the ``sclip``
    and ``n_clip`` attributes of ``EllipseSample`` are deprecated and
    will be removed in version 4.0. Use the new ``sigma_clip`` keyword
    and attribute instead. The deprecated keywords are equivalent to
    ``sigma_clip=SigmaClip(sigma=sclip, maxiters=n_clip,
    cenfunc='mean', stdfunc='std')``. [#2575]

  - The ``min_sma`` and ``max_sma`` limits of ``Ellipse.fit_image``
    are now inclusive. An isophote is fit at ``min_sma`` or
    ``max_sma`` if the semimajor axis reaches that value. Previously,
    such an isophote was not fit. [#2575]

  - ``Ellipse.fit_image`` now raises a ``ValueError`` if ``min_sma``
    or ``max_sma`` is NaN, if ``min_sma`` is larger than ``max_sma``,
    or if the starting semimajor axis length is not between them.
    Previously, the starting isophote was fit even if it was outside
    these limits. [#2575]

  - ``Ellipse.fit_isophote`` and ``EllipseFitter.fit`` now return an
    isophote with a stop code of 5, instead of -1, if no meaningful
    gradient could be measured or the ellipse diverged. The stop code
    of -1 is no longer used. [#2575]

  - ``Isophote`` now raises a ``ValueError`` for a sample with a
    negative or NaN semimajor axis length. Such an isophote previously
    had no measured values, so accessing them raised an
    ``AttributeError``. [#2576]

  - ``EllipseGeometry``, ``EllipseSample``, and
    ``Ellipse.fit_isophote`` now raise a ``ValueError`` for a negative
    or nonfinite semimajor axis length. Previously, ``fit_isophote``
    returned the central pixel isophote for a negative length, and a NaN
    length raised an unclear ``AttributeError``. [#2576]

  - The default ``EllipseGeometry`` of ``Ellipse``, used when no
    ``geometry`` is input, now has an orientation of 0 degrees
    instead of 90 degrees. Its center is now the center of the image,
    ``((nx - 1) / 2, (ny - 1) / 2)``, instead of ``(nx / 2, ny / 2)``,
    which was half a pixel away. [#2577]

  - The ``x_center_err``, ``y_center_err``, ``ellipticity_err``, and
    ``orientation_err`` attributes of an ``Isophote`` are now NaN if
    its geometry was not fitted, as in the STSDAS ``ellipse`` task, or
    if they could not be computed. This includes the isophotes with a
    stop code of 4 and the failed isophotes that ``Ellipse.fit_image``
    extracts again with the geometry of another isophote. Previously,
    they were computed from the fixed geometry, or set to 0. [#2577]

  - The ``intensity_err``, geometry error, and higher-order harmonic
    error values of the central pixel (``sma=0``) isophote are now NaN
    instead of 0. Its gradient and higher-order harmonic amplitudes
    are still 0, which model images need. [#2577]

  - ``IsophoteList.make_model_image`` now sets the pixel nearest to
    the center to the intensity of the central pixel isophote
    (``sma=0``), as in the STSDAS ``bmodel`` task, instead of the
    value interpolated from the smallest ellipses. [#2577]

  - ``EllipseGeometry.find_center`` now samples the image along two
    circles with radii of 4 and 8 pixels, as in the STSDAS ``ellipse``
    task, instead of a disk and a ring, and its default ``threshold``
    is now 1.0 instead of 0.1. The disk included the radial gradient of
    the galaxy in its standard deviation, and with the previous
    default, the centerer found an object in an image of pure noise.
    [#2577]

  - An isophote extracted without fitting now has a stop code of 1,
    instead of 4, if fewer than ``min_valid_fraction`` of its data
    points are valid, except in ``Ellipse.measure_isophotes``. Without
    ``max_sma``, ``Ellipse.fit_image`` stops growing outward at such
    an isophote. [#2577]

  - The ``maxiters`` and ``miniters`` inputs of ``Ellipse.fit_image``,
    ``Ellipse.fit_isophote``, and ``EllipseFitter.fit`` are now
    validated. A non-integer value raises a ``TypeError``, and a
    nonpositive ``maxiters`` or negative ``miniters`` raises a
    ``ValueError``. Previously, ``maxiters=0`` raised an unrelated
    ``AttributeError`` and a bool was used as an integer. [#2617]

  - The ``convergence`` and ``min_valid_fraction`` inputs of
    ``Ellipse.fit_image`` and ``Ellipse.fit_isophote``, and the
    ``max_gradient_rel_err`` input of ``Ellipse.fit_image``, are now
    validated. ``convergence`` must be a positive finite number,
    ``min_valid_fraction`` must be in the range [0, 1], and
    ``max_gradient_rel_err`` must be a positive number. Previously,
    NaN and negative values were accepted, and a
    ``min_valid_fraction`` larger than 1 returned no isophotes.
    [#2618]

  - The ``sma_interval`` input of ``IsophoteList.make_model_image``
    and ``build_ellipse_model`` must now be a positive finite number.
    Previously, zero raised a ``ZeroDivisionError`` and a negative
    value was accepted. [#2618]

  - The warning that ``Ellipse`` emits for nonfinite ``image`` values
    now reads "Input image contains nonfinite values (NaN or inf) that
    were automatically masked.", the same wording as the other tools.
    [#2619]

- ``photutils.morphology``

  - A ``wcs`` input of ``data_properties`` that is not a
    two-dimensional celestial WCS (e.g., the WCS of a spectral cube) is
    deprecated. It now emits a ``PhotutilsDeprecationWarning`` and is
    ignored, so the sky-based properties are ``None``. It will raise an
    error in version 4.0. [#2603, #2614, #2621]

  - ``data_properties`` and ``gini`` now raise a ``TypeError`` if
    ``mask`` is not a boolean array. Previously, a nonboolean mask was
    converted to a boolean array. [#2616]

  - ``gini`` now emits an ``AstropyUserWarning`` if any nonfinite
    ``data`` value is not already masked. These values were already
    excluded without a warning. [#2619]

- ``photutils.profiles``

  - ``RadialProfile``, ``CurveOfGrowth``, ``EnsquaredCurveOfGrowth``,
    and ``EllipticalCurveOfGrowth`` now raise a ``TypeError`` if
    ``mask`` is not a boolean array. Previously, a nonboolean mask
    raised an unrelated NumPy error or, for ``MaskedArray`` data, was
    converted to a boolean array. [#2616]

  - A non-integer ``subpixels`` input of ``RadialProfile``,
    ``CurveOfGrowth``, ``EnsquaredCurveOfGrowth``, and
    ``EllipticalCurveOfGrowth`` now raises a ``TypeError``. Previously,
    it raised a ``ValueError``. [#2617]

  - An ``axis_ratio`` input of ``EllipticalCurveOfGrowth`` that is not
    a real number now raises a ``TypeError``. Previously, ``True`` was
    accepted as an axis ratio of 1. [#2618]

  - The warning that ``RadialProfile``, ``CurveOfGrowth``,
    ``EnsquaredCurveOfGrowth``, and ``EllipticalCurveOfGrowth`` emit for
    nonfinite ``data`` values now reads "Input data contains nonfinite
    values (NaN or inf) that were automatically masked.", the same
    wording as the other tools. Nonfinite ``error`` values now emit a
    separate warning that names ``error``. [#2619]

- ``photutils.psf``

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now require the
    x and y source position columns of ``init_params`` and of the
    ``finder`` table to have the same suffix. Previously, columns
    from different conventions (e.g., ``x_centroid`` and ``y_peak``)
    were silently combined. Such tables now raise a ``ValueError``
    unless they also contain a matching pair of columns. [#2566]

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now prefer
    fitted columns over initial columns in ``init_params``, so a
    previous results table restarts the fit from its fitted values.
    A row with a nonfinite or masked fitted value uses its initial
    values. [#2566]

  - ``PSFPhotometry``, ``IterativePSFPhotometry``, and
    ``extract_stars`` now search for the source position columns in
    the same priority order. The columns with the ``_fit`` and
    ``_init`` suffixes are used first, followed by the ``x`` and ``y``
    columns and then the columns with the ``_0``, ``_centroid``,
    ``_center``, ``_cen``, ``_pos``, and ``_peak`` suffixes. As a
    result, ``extract_stars`` now uses a pair of fitted or initial
    position columns before the ``x`` and ``y`` columns, unless the
    catalog has a ``skycoord`` column. Previously, ``PSFPhotometry``
    and ``IterativePSFPhotometry`` used the ``x_peak`` and ``y_peak``
    columns before the ``_cen`` and ``_pos`` columns. A name with an
    underscore (e.g., ``x_centroid``) is now always used before the
    name without it (e.g., ``xcentroid``). [#2566]

  - The ``make_model_image`` and ``make_residual_image`` methods of
    ``PSFPhotometry`` and ``IterativePSFPhotometry`` with
    ``include_local_bkg=True`` now include the mean of the finite
    local backgrounds of the sources where their ``psf_shape`` regions
    overlap. Previously, the local background of every overlapping
    source was included, so the background was counted more than once.
    [#2601]

  - ``extract_stars`` now raises a ``ValueError`` if a catalog gives
    the star positions in sky coordinates and the ``wcs`` attribute
    of the corresponding ``NDData`` input is not a two-dimensional
    celestial WCS. Previously, it failed with an unrelated error. If
    the star positions are given in pixel coordinates, such a ``wcs``
    attribute is deprecated. It now emits a
    ``PhotutilsDeprecationWarning`` and is ignored, so the
    ``wcs_large`` attribute of the extracted stars is ``None``. It will
    raise an error in version 4.0. [#2603, #2614, #2621]

  - A ``wcs_large`` input of ``EPSFStar`` that is not a
    two-dimensional celestial WCS (e.g., the WCS of a spectral cube) is
    deprecated. It now emits a ``PhotutilsDeprecationWarning`` and is
    ignored. It will raise an error in version 4.0. [#2603, #2614,
    #2621]

  - A ``wcs`` attribute of an ``NDData`` input to ``PSFPhotometry``
    or ``IterativePSFPhotometry`` that is not a two-dimensional
    celestial WCS (e.g., the WCS of a long-slit spectrum) is
    deprecated. It now emits a ``PhotutilsDeprecationWarning`` and is
    ignored, as before, so the results table has no sky columns. It
    will raise an error in version 4.0. [#2614]

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now raise a
    ``TypeError`` if ``mask`` or the mask of an ``NDData`` input is not
    a boolean array. Previously, a nonboolean mask was converted to a
    boolean array. ``fit_2dgaussian`` and ``fit_fwhm`` now raise a
    ``TypeError`` if ``mask`` is not a boolean array. Previously, they
    raised an unrelated NumPy error. [#2616]

  - A non-integer ``n_threads``, ``fitter_maxiters``, or
    ``group_warning_threshold`` input of ``PSFPhotometry`` and
    ``IterativePSFPhotometry``, and a non-integer ``n_nodes`` input of
    ``MoffatPRF`` and ``AiryDiskPRF``, now raises a ``TypeError``.
    Previously, it raised a ``ValueError``. The ``maxiters`` input of
    ``IterativePSFPhotometry`` now also raises a ``TypeError`` for a
    float with an integral value (e.g., ``3.0``), which was previously
    accepted. [#2617]

  - An ``aperture_radius`` input of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` that is not a real number (e.g., a bool)
    now raises a ``TypeError``. Previously, it raised a ``ValueError``,
    and ``numpy.True_`` was accepted as a radius of 1. [#2617]

  - The ``bbox_factor`` input of the analytic PSF and PRF models (e.g.,
    ``GaussianPSF`` and ``MoffatPRF``), the ``min_separation`` input of
    ``SourceGrouper``, and the ``center_accuracy`` and
    ``converged_fraction`` inputs of ``EPSFBuilder`` now raise a
    ``ValueError`` if they are nonpositive, NaN, or infinite and a
    ``TypeError`` if they are not real numbers. Previously, a
    nonpositive ``bbox_factor`` gave an invalid bounding box and a NaN
    ``center_accuracy`` was accepted. [#2617]

  - A non-integer size or shape input of the PSF tools now raises a
    ``TypeError``. Previously, it raised a ``ValueError``. This
    applies to ``fit_shape`` (``PSFPhotometry``,
    ``IterativePSFPhotometry``, ``EPSFBuilder``, ``fit_2dgaussian``,
    and ``fit_fwhm``), ``sub_shape`` (``IterativePSFPhotometry``),
    ``oversampling`` (``EPSFBuilder``, ``ImagePSF``,
    ``GriddedPSFModel``, and ``make_epsf_from_psf``),
    ``recentering_boxsize`` and ``shape`` (``EPSFBuilder``),
    ``fit_boxsize`` (``EPSFFitter``), ``size`` (``extract_stars``),
    and ``model_shape`` (``make_psf_model_image``). [#2617]

  - The warning that ``PSFPhotometry``, ``IterativePSFPhotometry``,
    ``fit_2dgaussian``, ``fit_fwhm``, ``EPSFStar``, and
    ``extract_stars`` emit for nonfinite ``data`` values now reads
    "Input data contains nonfinite values (NaN or inf) that were
    automatically masked.", the same wording as the other tools. [#2619]

  - ``EPSFStar`` and ``extract_stars`` no longer warn about nonfinite
    ``data`` values whose weight is already zero. [#2619]

  - An ``ImagePSF`` ``origin`` that is a ``Quantity`` or does not
    contain real numbers now raises a ``TypeError``, and the error
    messages for an ``origin`` without exactly two finite values
    changed. The ``origin`` attribute is now always a float array.
    [#2627]

  - The ``seed`` keyword of ``SourceGroups.plot`` is deprecated and
    renamed to ``rng``, as recommended by SPEC 7. [#2632]

- ``photutils.psf_matching``

  - A non-integer ``order`` input of ``resize_psf`` now raises a
    ``TypeError``. Previously, it raised a ``ValueError``. An infinite
    ``regularization`` input of ``make_wiener_kernel`` now raises a
    ``ValueError``, and one that is not a real number raises a
    ``TypeError``. [#2617]

  - An ``alpha`` or ``beta`` input of ``SplitCosineBellWindow`` (and
    of the window classes based on it) that is not a real number now
    raises a ``TypeError``. Previously, ``True`` was accepted as 1.
    [#2618]

  - ``make_psf_model_image`` is deprecated and will be removed in
    version 4.0. Use ``photutils.simulation.make_random_image`` instead.
    [#2634]

- ``photutils.segmentation``

  - The ``SourceCatalog`` ``eccentricity``, ``elongation``, and
    ``ellipticity`` properties now return plain arrays instead of
    dimensionless ``Quantity`` objects. Until version 4.0, the arrays
    still provide the ``value`` and ``unit`` attributes and the ``to``
    and ``to_value`` methods of a ``Quantity``, which now emit a
    deprecation warning. The ``to_table`` columns of these properties
    remain dimensionless ``Quantity`` columns until version 4.0.
    [#2591]

  - The ``SourceCatalog`` ``moments`` and ``moments_central``
    properties are now NaN for a completely masked source. Previously,
    the raw moments and the zeroth central moment were zero. A
    source whose ``data`` values are all nonfinite is completely
    masked, so its moments, centroid, and shape properties are now
    NaN, also where its ``convolved_data`` values are finite.
    Previously, they were measured from the ``convolved_data``
    values. If such a source is in a ``detection_catalog``, the
    catalogs measured with it now have a NaN ``circular_photometry``
    flux and no circular aperture or cutout for the source. [#2591]

  - The ``SourceCatalog`` ``error_cutout``, ``error_cutout_masked``,
    ``background_cutout``, ``background_cutout_masked``, and
    ``local_background_aperture`` properties now return a list of
    ``None`` values when they are not available (e.g., if ``error``
    was not input). Previously, they returned an object array of
    ``None`` values, although they return a list when they are
    available. [#2591]

  - The ``SourceCatalog`` ``sky_centroid_ra_err`` and
    ``sky_centroid_dec_err`` properties, and the corresponding
    ``sky_centroid_win_*`` and ``sky_centroid_quad_*`` properties, are
    deprecated and renamed to ``sky_centroid_lon_err`` and
    ``sky_centroid_lat_err`` (and the corresponding ``_win`` and
    ``_quad`` properties). The errors are along the longitude and
    latitude directions of the celestial frame of the ``wcs``, which
    are Right Ascension and Declination only for an equatorial frame.
    [#2594]

  - A ``wcs`` input of ``SourceCatalog`` that is not a two-dimensional
    celestial WCS (e.g., the WCS of a spectral cube) is deprecated. It
    now emits a ``PhotutilsDeprecationWarning`` when the catalog is
    created and is ignored, so the sky-based properties are ``None``.
    It will raise an error in version 4.0. Previously, such an input
    failed only when a sky-based property was accessed, with an
    unrelated error or invalid sky coordinates. [#2603, #2614, #2621]

  - The ``SourceCatalog`` quadratic centroid (``centroid_quad`` and
    the properties derived from it) now returns the isophotal centroid
    (NaN where the isophotal centroid is NaN), with the isophotal
    centroid errors, for a source whose peak pixel is at the edge of its
    bounding-box cutout. Previously, it returned the position of the
    peak pixel with NaN errors. The ``centroid_quad_fallback`` property
    is ``True`` for such a source, as before. [#2609]

  - ``detect_threshold``, ``detect_sources``, ``SourceFinder``,
    ``SourceCatalog``, and ``SegmentationImage.remove_masked_labels``
    now raise a ``TypeError`` if ``mask`` is not a boolean array.
    Previously, a nonboolean mask was converted to a boolean array.
    [#2616]

  - A non-integer ``n_pixels`` or ``n_levels`` input of
    ``detect_sources``, ``deblend_sources``, and ``SourceFinder``
    now raises a ``TypeError``. This includes a float with an
    integral value (e.g., ``5.0``) and a bool, which were previously
    accepted. A non-integer ``n_threads`` input of ``deblend_sources``,
    ``SourceFinder``, and ``SourceCatalog``, and a non-integer
    ``local_bkg_width`` or ``adaptive_max_iter`` input of
    ``SourceCatalog``, also raises a ``TypeError``. Previously, these
    inputs raised a ``ValueError`` or were accepted. A nonpositive
    ``n_pixels`` input of ``SourceFinder`` now raises a ``ValueError``
    when the class is created. Previously, it raised an error only
    when the class was called. [#2617]

  - The ``relabel`` input of ``deblend_sources`` must now be a bool,
    as for ``SourceFinder``. Previously, any value was used for its
    truth value. [#2617]

  - The ``start_label`` input of
    ``SegmentationImage.relabel_consecutive``, the ``new_label`` input
    of ``SegmentationImage.reassign_label`` and
    ``SegmentationImage.reassign_labels``, and the ``border_width``
    input of ``SegmentationImage.remove_border_labels`` now raise a
    ``TypeError`` if they are not integers. Previously, a NaN
    ``start_label`` set every label to zero, a float ``start_label`` or
    ``new_label`` was truncated or accepted, and a float
    ``border_width`` raised an unrelated error. [#2617]

  - The ``kron_params`` and ``adaptive_max_shift`` and
    ``adaptive_max_moment`` inputs of ``SourceCatalog``, the
    ``radius`` input of ``SourceCatalog.circular_photometry``, the
    ``fraction`` input of ``SourceCatalog.flux_radius``, the ``scale``
    input of ``SourceCatalog.make_adaptive_apertures``, the ``fwhm``
    input of ``make_2dgaussian_kernel``, the ``n_sigma`` input of
    ``detect_threshold``, and the ``contrast`` input of
    ``deblend_sources`` and ``SourceFinder`` now raise a ``ValueError``
    if they are NaN, infinite (except ``adaptive_max_shift``), or out
    of range and a ``TypeError`` if they are not real numbers.
    Previously, NaN values were accepted and gave NaN results, and
    the ``adaptive_max_shift``, ``adaptive_max_moment``, and ``scale``
    inputs raised a ``ValueError`` for a wrong type. [#2617]

  - The ``scale`` input of the ``SegmentationImage`` ``to_patches``,
    ``get_patch``, ``get_patches``, and ``plot_patches`` methods must
    now be a positive finite number. Previously, a negative or NaN
    ``scale`` was accepted. An array ``scale``, which was previously
    accepted and scaled each axis separately, now raises a
    ``TypeError``. [#2618]

  - A non-integer ``size`` input of ``make_2dgaussian_kernel`` and
    ``SegmentationImage.make_source_mask`` now raises a ``TypeError``.
    Previously, it raised a ``ValueError``. A nonpositive ``size`` of
    ``SegmentationImage.make_source_mask`` now raises a ``ValueError``.
    Previously, it raised an unrelated NumPy error. [#2617]

  - The warning that ``detect_threshold`` emits for nonfinite ``data``
    values now reads "Input data contains nonfinite values (NaN or inf)
    that were automatically masked.", the same wording as the other
    tools. With a ``SigmaClip`` instance, this warning replaces the
    astropy sigma-clipping warning and is emitted only for the values
    that are not already masked. [#2619]

  - The ``origin`` keyword of the ``SegmentationImage``
    ``to_patches``, ``get_patch``, ``get_patches``, and
    ``plot_patches`` methods and of the ``SourceCatalog``
    ``plot_circular_apertures``, ``plot_kron_apertures``, and
    ``plot_adaptive_apertures`` methods must now contain exactly two
    finite real numbers. Otherwise, a ``ValueError`` or ``TypeError``
    is raised. Previously, an invalid ``origin`` raised an unclear
    error or was silently accepted, and a ``Quantity`` ``origin`` lost
    its unit without an error. [#2627]

  - ``SegmentationImage`` now raises a ``TypeError`` for an
    ``astropy.utils.masked.Masked`` array, as it does for a
    ``numpy.ma.MaskedArray``. Previously, the mask was ignored.
    [#2628]

  - The ``seed`` keyword of the ``SegmentationImage`` ``make_cmap``
    and ``reset_cmap`` methods is deprecated and renamed to ``rng``,
    as recommended by SPEC 7. [#2632]

  - The ``border_width`` keyword of
    ``SegmentationImage.remove_border_labels`` is deprecated and renamed
    to ``border``. [#2633]

- ``photutils.utils``

  - ``NoDetectionsWarning`` is now a subclass of
    ``AstropyUserWarning`` instead of ``AstropyWarning``, like the
    other Photutils warnings. Warning filters for ``UserWarning`` or
    ``AstropyUserWarning`` now also match it. [#2565]

  - ``compute_pixel_areas`` and ``compute_pixel_area_map`` now raise a
    ``TypeError`` for a ``wcs`` input that is not a WCS object and a
    ``ValueError`` for a WCS that does not have exactly two pixel
    dimensions. Previously, such inputs raised an ``AttributeError`` or
    an unrelated error. [#2603]

  - ``ImageDepth`` now raises a ``TypeError`` if ``mask`` is not a
    boolean array. Previously, a nonboolean mask was converted to a
    boolean array. [#2616]

  - A non-integer ``n_apertures`` or ``n_iters`` input of
    ``ImageDepth``, ``n_neighbors`` or ``leafsize`` input of
    ``ShepardIDWInterpolator``, ``n_colors`` input of
    ``make_random_cmap``, ``radius`` input of ``circular_footprint``,
    or ``step`` input of ``compute_pixel_area_map`` now raises a
    ``TypeError``. This includes a float with an integral value
    (e.g., ``circular_footprint(2.0)``), which was previously accepted
    by ``circular_footprint`` and ``ShepardIDWInterpolator``. The
    ``aper_radius``, ``n_sigma``, and ``mask_pad`` inputs of
    ``ImageDepth`` now raise a ``ValueError`` if they are NaN,
    infinite, or out of range and a ``TypeError`` if they are not real
    numbers. Previously, a NaN ``n_sigma`` gave NaN depths. [#2617]

  - A ``sigma_clip`` input of ``ImageDepth`` that is a callable but
    not an astropy ``SigmaClip`` instance is deprecated and will raise
    a ``TypeError`` in version 4.0. [#2618]

  - The ``seed`` keyword of ``make_random_cmap`` and ``ImageDepth``
    and the ``seed`` attribute of ``ImageDepth`` are deprecated and
    renamed to ``rng``, as recommended by SPEC 7. [#2632]


3.1.1 (2026-10-16)
------------------

General
^^^^^^^

- Importing the top-level ``photutils`` package and subpackages is now
  faster. [#2512]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed the ``to_pixel`` methods of ``SkyEllipticalAperture``,
    ``SkyEllipticalAnnulus``, ``SkyRectangularAperture``, and
    ``SkyRectangularAnnulus`` for an aperture whose position frame
    differs from the WCS celestial frame (e.g., ICRS positions with a
    Galactic WCS). The rotation angle ``theta`` is again measured in
    the frame of the aperture position. [#2514]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - Restored the ``photutils.aperture.stats.DEFAULT_COLUMNS`` constant,
    which was removed in 3.1.0 without a deprecation period. It contains
    the 3.0 default columns, which do not include the ``flags`` column.
    It is now deprecated and will be removed in version 4.0. Use the
    ``ApertureStats.default_columns`` attribute instead. [#2517]

- ``photutils.segmentation``

  - Restored the ``photutils.segmentation.catalog.DEFAULT_COLUMNS``
    constant, which was removed in 3.1.0 without a deprecation period.
    It contains the 3.0 default columns, which do not include the
    ``flags`` column. It is now deprecated and will be removed in
    version 4.0. Use the ``SourceCatalog.default_columns`` attribute
    instead. [#2517]


3.1.0 (2026-10-13)
------------------

General
^^^^^^^

- The minimum required Python is now 3.12. [#2366]

- The minimum required Astropy is now 7.0. [#2401]

- The minimum required SciPy is now 1.15. [#2365]

- The minimum required regions is now 0.10. [#2266]

- The minimum required Matplotlib is now 3.10. [#2401]

- The minimum required gwcs is now 0.22. [#2266]

- The minimum required Shapely is now 2.1. [#2266]

- The minimum required tqdm is now 4.67. [#2266]

- The ``asdf`` and ``asdf-astropy`` packages are now optional
  dependencies. [#2211]

- The ``pytest-astropy`` package is no longer required to run the test
  suite. The ``test`` extra now lists the individual pytest plugins.
  [#2486]

- scikit-image is no longer an optional dependency. The compiled
  watershed kernel replaced its only runtime use. [#2439]

- SciPy is now also a build-time dependency. Its Cython interface to
  the Brent root finder is used by the compiled code that computes the
  ``SourceCatalog`` flux radii. [#2406]

- All lazily computed class attributes now use
  ``functools.cached_property`` instead of the astropy ``lazyproperty``
  decorator. [#2366]

New Features
^^^^^^^^^^^^

- Added an ASDF extension with converters to serialize all photutils
  apertures and PSF models. [#2211, #2335, #2341, #2498]

- ``photutils.aperture``

  - Added a new ``AperturePhotometry`` class, which is now the
    recommended tool for aperture photometry. It uses a results-object
    pattern, similar to ``ApertureStats``. The class is immutable after
    construction, so instances are thread-safe and independent frames
    can be processed concurrently. [#2328, #2331]

  - Added an ``n_threads`` keyword to ``AperturePhotometry`` and
    ``ApertureStats`` to compute the aperture sums and statistics
    using multiple threads. The aperture positions are divided into
    chunks and processed concurrently, producing results identical
    to the single-threaded computation. [#2367]

  - Rectangular apertures now support the ``method='exact'`` mask mode.
    Previously this fell back to a 32x subpixel approximation. [#2291]

  - Significantly improved the performance of aperture photometry,
    typically by factors of ~2-25 depending on the aperture shape and
    overlap method, by computing all sources in a single call into
    compiled code. The computation also releases the GIL and uses no
    global state, so aperture photometry can now be parallelized across
    threads, including on free-threaded Python builds. [#2292, #2441,
    #2451]

  - Added new ``PolygonAperture`` and ``SkyPolygonAperture`` classes
    for polygon apertures defined by a fixed shape applied at one or
    more positions. [#2297]

  - Added ``to_polygon`` methods to the circular, elliptical, and
    rectangular apertures (both pixel and sky variants) to convert them
    to ``PolygonAperture`` or ``SkyPolygonAperture`` objects. [#2298]

  - Added ``segmentation_image``, ``labels``, and ``mask_method``
    keywords to ``AperturePhotometry`` and ``ApertureStats`` to mask or
    correct the flux from neighboring sources within an aperture using a
    ``SegmentationImage``. [#2309, #2321, #2328, #2440]

  - Significantly improved the performance of elliptical, rectangular,
    and convex polygon aperture photometry, typically by a factor of ~2.
    [#2310]

  - Significantly improved the performance of ``ApertureStats``,
    typically by factors of ~5-15 depending on the requested
    properties, by computing all sources in a single call into compiled
    code. Sigma-clipped statistics are also computed in compiled code
    for the common ``SigmaClip`` configurations. [#2314, #2446]

  - Added ``mean_err`` and ``median_err`` properties to
    ``ApertureStats`` providing the standard error of the mean and the
    standard error of the median, respectively, for each aperture.
    [#2314]

  - Added a ``ddof`` keyword to ``ApertureStats`` to set the delta
    degrees of freedom used when computing the ``var`` and ``std``
    properties. The default is ``ddof=0`` (population variance), and
    ``ddof=1`` gives the sample (unbiased) variance. [#2314]

  - Added per-source bitwise quality flags to aperture photometry and
    statistics. The ``AperturePhotometry`` and ``ApertureStats``
    classes provide a ``flags`` attribute (and a ``'flags'`` column, or
    ``'flags_<i>'`` columns for multiple apertures, in their default
    ``to_table()`` output). The ``ApertureStats.flags`` property reports
    conditions from both the "center"-method footprint used by the
    value statistics and the ``sum_method`` footprint used by the sum
    properties. A new ``decode_aperture_flags`` function decodes the
    flag values into human-readable names, and both classes have a
    ``decode_flags`` convenience method that returns a dictionary keyed
    by aperture position id. [#2327, #2328, #2362, #2379, #2400]

  - Added validation of the ``ApertureStats.to_table()`` ``columns``
    keyword. [#2329]

  - Improved the performance of the sigma-clipped ``ApertureStats``
    order statistics (``min``, ``max``, ``median``), ``mad_std``,
    and biweight properties. [#2364]

  - Added an ``as_ellipse`` keyword to the ``to_pixel`` and ``to_sky``
    methods of ``CircularAperture``, ``CircularAnnulus``,
    ``SkyCircularAperture``, and ``SkyCircularAnnulus``. If `True`, the
    image of the circle under the local linear WCS is returned as an
    elliptical aperture, which differs from a circle when the pixels are
    not square or the WCS is sheared. [#2428]

  - The ``to_pixel`` methods of the sky apertures now invert the WCS
    once, for the aperture positions, and reuse that pixel position
    for the shape conversion. The elliptical and rectangular annuli
    convert both of their shapes with one evaluation of the local WCS
    Jacobian in each direction. Together with the faster WCS helpers,
    the ``to_sky`` and ``to_pixel`` methods of all apertures are two to
    five times faster. [#2425]

  - Added an ``ApertureStats`` ``sky_orientation`` property providing
    the position angle on the sky of the source major axis, measured
    from North toward East, computed by transporting the pixel
    covariance matrix through the local WCS Jacobian. [#2433]

- ``photutils.background``

  - Updated ``LocalBackground`` so that ``Quantity`` input data is
    supported, consistent with the background estimator classes and
    ``Background2D``. The result is a ``Quantity`` with the same unit as
    the input data. [#2363]

  - Added an ``n_threads`` keyword to ``Background2D`` to compute the
    box statistics using multiple threads. The results are identical
    to the single-threaded computation. The underlying sigma-clipping
    and statistics kernels release the GIL, so multithreading can
    significantly speed up the background estimation for large
    images. [#2363]

  - The ``Background2D`` ``n_threads`` keyword also multithreads
    the interpolation of the low-resolution meshes to the full-size maps
    returned by the ``background`` and ``background_rms`` properties
    (for the 'reflect' and 'mirror' interpolation boundary modes, with
    SciPy 1.16 or later). The multithreaded maps are identical to the
    single-threaded maps up to floating-point rounding. [#2365]

  - Significantly improved the performance of ``Background2D`` by
    computing the sigma clipping and the box statistics in a
    single combined pass in compiled code when the ``sigma_clip``,
    ``bkg_estimator``, and ``bkg_rms_estimator`` inputs are among the
    standard supported options. This includes all of the standard
    photutils background and background RMS estimator classes. The
    Cython code releases the GIL and composes with the ``n_threads``
    keyword. Unsupported inputs (e.g., custom estimator callables) fall
    back to the previous implementation and produce the same results as
    before. [#2364]

  - Improved the performance of the background and background RMS
    estimator classes when called with ``axis=None`` (the default)
    and a supported ``sigma_clip`` by routing the sigma clipping
    through astropy's fast C implementation. [#2364]

  - Significantly improved the performance of ``LocalBackground``
    when the ``bkg_estimator`` is a standard photutils estimator class,
    by computing the local backgrounds for all positions with the
    batched ``ApertureStats`` kernels instead of a Python loop over the
    apertures. [#2364]

  - Added an ``n_threads`` keyword to ``LocalBackground``, passed
    through to its internal ``ApertureStats`` computation to measure
    the local backgrounds using multiple threads. The results are
    identical to the single-threaded computation. [#2367]

- ``photutils.centroids``

  - Added a ``centroid_symmetry`` function that calculates the center
    of a source as its point of maximal point symmetry. It is the
    default ``recentering_func`` of ``EPSFBuilder``, which centers
    an ePSF on its core instead of its center of mass. [#2475, #2487,
    #2488]

- ``photutils.detection``

  - Added validation of the ``StarFinderCatalogBase.to_table()``
    ``columns`` keyword. This is the base class used by the
    ``DAOStarFinder``, ``IRAFStarFinder``, and ``StarFinder`` catalogs.
    The ``columns`` keyword now accepts a single string in addition to a
    list of column names. [#2329]

  - Added a ``min_n_pixels`` keyword to ``IRAFStarFinder`` to set the
    minimum number of positive sky-subtracted pixels within the kernel
    footprint that a source must have. It is equivalent to the
    ``npixmin`` parameter in IRAF's starfind. [#2510]

- ``photutils.isophote``

  - Optimized the ``build_ellipse_model_c`` Cython extension by
    adding module-level compiler directives (``boundscheck=False``,
    ``wraparound=False``, ``cdivision=True``), using C-contiguous memory
    views, declaring ``math.h`` functions as ``nogil``, and replacing
    Python function-pointer dispatch with a direct ``if``/``else``
    branch for harmonic corrections. The module is now also marked as
    ``freethreading_compatible=True``. [#2293]

  - Added validation of the ``IsophoteList.to_table()`` ``columns``
    keyword. Also restored the ``npix_e`` and ``npix_c`` properties to
    the ``columns='all'`` output. [#2329]

- ``photutils.profiles``

  - Improved the performance of the profile classes by computing the
    aperture photometry and unmasked areas for all radii in a single
    batched ``AperturePhotometry`` call instead of one photometry and
    one area calculation per radius. Profile construction is now ~3x
    faster. [#2371]

  - The profile classes are now thread-safe. All lazily computed
    attributes cache raw (unnormalized) values that are immutable
    once computed. [#2371]

- ``photutils.psf``

  - Improved ``GriddedPSFModel`` evaluation performance by ~20-25%
    through optimizations that reduce per-evaluation overhead and
    streamline interpolation calculations. [#2289, #2307]

  - ``GriddedPSFModel`` and ``ImagePSF`` now evaluate their
    interpolating splines, and the spline derivatives used by
    ``fit_deriv``, with a compiled kernel instead of separate ``scipy``
    spline calls. For fit regions of 5 x 5 to 25 x 25 pixels,
    ``GriddedPSFModel`` evaluation is ~3-8x faster and its ``fit_deriv``
    is ~6-14x faster, and ``ImagePSF`` evaluation is ~1.2-3x faster and
    its ``fit_deriv`` is ~2-5x faster. The models also cache only one
    set of spline coefficients, which is about a third of the memory
    that the cached splines used when ``fit_deriv`` is evaluated. The
    ``GriddedPSFModel`` cache is no longer included when the model is
    pickled. [#2455, #2456]

  - The ``ImagePSF.copy`` method now builds the cached interpolating
    spline on the model before copying it, so that the copies share
    the spline instead of each building their own. ``PSFPhotometry``
    and ``IterativePSFPhotometry`` copy the model for every source and
    previously rebuilt the spline each time. PSF photometry with a
    361 x 361 pixel PSF image is ~6x faster. [#2456]

  - Added a ``STDPSFGrid.grid_shape`` property returning the ``(ny,
    nx)`` shape of the ePSF grid. [#2347]

  - Added an ``n_threads`` keyword to ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` to fit the source groups using multiple
    threads. The results are identical to the single-threaded
    computation. The fitting holds the Python global interpreter
    lock (GIL), so multithreading speeds up the fitting only on a
    free-threaded Python build. When the GIL is enabled, a warning is
    issued and the sources are fitted in a single thread. [#2457]

  - Added a ``GriddedPSFModel.grid_shape`` property returning the
    ``(ny, nx)`` shape of the ePSF grid, matching the ``STDPSFGrid``
    property of the same name. It replaces the ``grid_shape`` metadata
    key, which has been removed. [#2360]

  - ``STDPSFGrid`` and the ``GriddedPSFModel`` ``read`` method now
    accept path-like inputs (e.g., ``pathlib.Path``) in addition to
    strings. [#2355]

  - ``SourceGrouper`` now scales to large source lists by computing
    the connected components of the minimum-separation graph with a
    KD-tree instead of building a dense pairwise distance matrix.
    [#2389]

  - Added an analytic Jacobian (``fit_deriv``) to ``ImagePSF`` and
    ``GriddedPSFModel``, which allows the fitter to skip the
    finite-difference Jacobian during PSF fitting. This removes roughly
    60% of the model evaluations performed during fitting. With
    ``fill_value=None``, a point outside the PSF image takes the value
    at the nearest point on the image edge, so its position derivative
    along that axis is zero. [#2393, #2455, #2456]

  - Added ``MoffatPRF`` and ``AiryDiskPRF`` models, which are Moffat
    and Airy disk profiles integrated over the detector pixels. Unlike
    ``MoffatPSF`` and ``AiryDiskPSF``, they conserve flux for an
    undersampled PSF and give unbiased fluxes when fit to the pixel
    values of an image, with fittable shape parameters. [#2473]

  - Added an analytic Jacobian (``fit_deriv``) to ``GaussianPRF``,
    ``CircularGaussianPRF``, ``CircularGaussianSigmaPRF``,
    ``MoffatPSF``, and ``AiryDiskPSF``. Astropy fitters use it in place
    of finite-difference derivatives. [#2472]

  - The ``extract_stars`` function now accepts a plain 2D array, or a
    list of 2D arrays, as the input ``data``. An ``NDData`` object is
    needed only to input an uncertainty, a mask, or a WCS. [#2481]

  - Added a ``constrain_fluxes`` method to ``LinkedEPSFStar`` and a
    ``constrain_fluxes`` keyword to ``EPSFBuilder`` (default `True`)
    that constrains the fluxes of linked stars (the same star observed
    in multiple dithered images) to their mean value after each fitting
    iteration, in addition to their centers. This breaks the degeneracy
    between the flux of a star and its subpixel position caused by
    intra-pixel sensitivity variations, which would otherwise be
    absorbed into the ePSF. [#2420]

  - Added ``smoothing_kernel`` and ``fit_shape`` attributes to
    ``EPSFBuildResults`` that report the smoothing kernel and fitting
    box used in the final iteration. [#2421]

  - Added an ``alias_passband`` keyword to ``EPSFBuilder`` that
    controls the low-pass filter that is applied to an oversampled
    ePSF in each iteration. The filter removes structure that repeats
    with a period of one detector pixel or shorter. The keyword sets
    the highest spatial frequency that the filter leaves unchanged,
    in cycles per detector pixel, which corresponds to a period of
    ``1 / alias_passband`` detector pixels. The default of ``'auto'``
    uses 0.8 (0.7 for an oversampling factor of 2). A value of 0.85
    or 0.9 recovers the peak of the ePSF of a strongly undersampled
    detector, 0.7 rejects more noise for better-sampled data, and `None`
    turns the filter off. [#2465]

  - Added a ``refinement_iters`` keyword to ``EPSFBuilder`` (default
    5). After the building iterations, the ePSF is refined for an
    oversampling factor of 4 or larger. Each refinement iteration
    updates the ePSF with the star centers and fluxes held fixed, using
    a weaker low-pass filter that keeps structure that repeats with
    a period of about one detector pixel, and then refits the stars.
    This restores the real signal of an undersampled ePSF that the
    alias low-pass filter of the building iterations removes, which
    otherwise shows as a ripple pattern along the row and the column
    through the center of the ePSF. The convergence attributes of
    ``EPSFBuildResults`` then describe the last refinement iteration.
    [#2465]

  - Added ``iteration_epsfs`` and ``iteration_info`` attributes to
    ``EPSFBuildResults`` that hold the ePSF image and the convergence
    statistics of each building and refinement iteration, an
    ``initial_epsf`` attribute that holds the image of the input ePSF
    (if any), and a ``plot_iterations`` method that plots the ePSF after
    each iteration and its change from the previous one. [#2466, #2477]

  - Added a ``center_asymmetry`` attribute to ``EPSFBuildResults`` that
    gives the offset of the center of mass of the built ePSF from its
    symmetry center, i.e., how much the measured star positions depend
    on the definition of the ePSF center. [#2488]

  - Added a ``wing_smoothing`` keyword to ``EPSFBuilder`` (default
    `True`). The wings of the final ePSF, beyond 3.5 FWHM from its
    center, are now smoothed with least-squares quadratic fits in boxes
    1.25 to 1.75 FWHM wide, which lowers their noise. The core of the
    ePSF changes only by the renormalization of the smoothed ePSF
    (less than 0.03 percent in tests). The smoothing also removes real
    structure in the wings that is finer than about two FWHM, so set
    ``wing_smoothing=False`` for large star samples of high
    signal-to-noise. With an oversampling factor of 1 it can make the
    wings of a strongly undersampled ePSF less accurate. [#2467]

  - Added a ``converged_fraction`` keyword to ``EPSFBuilder`` (default
    0.95) giving the fraction of the successfully fitted stars whose
    centers must change by less than ``center_accuracy`` between
    iterations for the build to converge, so that a few spurious or
    contaminated stars whose centers never settle do not prevent
    convergence. The fraction achieved in the final iteration is
    reported in the new ``final_converged_fraction`` attribute of
    ``EPSFBuildResults``. Set ``converged_fraction=1.0`` for the
    previous behavior. [#2422]

  - ``EPSFBuilder`` now builds the ePSF spline interpolators once per
    iteration instead of once per star and stacks the star residuals
    in a single vectorized operation instead of a loop over the stars,
    which makes each build iteration about 20% faster. [#2422]

  - Added a ``PSFPhotometry`` and ``IterativePSFPhotometry`` flag (bit
    4096, ``position_outside_fit_region``) that is set when the
    fitted source position is outside the region of fitted data, which
    is the ``fit_shape`` box around the initial position, trimmed to
    the input image. [#2450]

  - Added a ``make_epsf_from_psf`` function that makes an ePSF
    image from an oversampled PSF image whose values are samples
    of the PSF and are not integrated over the detector pixels. Image
    PSF models made from such an image do not conserve flux for
    undersampled PSFs. The ``midpoints`` keyword gives an ePSF with
    the PSF center on its central grid point for a PSF that is
    centered on an even-sized image. [#2470]

- ``photutils.segmentation``

  - Added validation of the ``SourceCatalog.to_table()`` ``columns``
    keyword. [#2329]

  - ``SegmentationImage`` objects now always have an ``info`` attribute,
    a dictionary containing auxiliary information. Segmentation
    images returned by ``deblend_sources`` store the input labels
    affected by deblending warnings under ``'non_positive_min_labels'``
    and ``'too_many_markers_labels'`` keys. [#2378]

  - Added a ``get_label_mapping`` method to ``SegmentationImage`` to find
    the mapping of labels to another segmentation image defined on the
    same pixel grid, e.g., mapping the original (parent) labels to the
    deblended (child) labels between segmentation images made before
    and after deblending. [#2382]

  - Added ``SourceCatalog`` ``centroid_err``, ``x_centroid_err``,
    ``y_centroid_err``, ``centroid_win_err``, ``x_centroid_win_err``,
    ``y_centroid_win_err``, ``centroid_quad_err``,
    ``x_centroid_quad_err``, and ``y_centroid_quad_err`` properties
    providing the 1-sigma errors on the isophotal, windowed, and
    quadratic centroid positions, propagated from the input ``error``
    array. [#2397]

  - Added ``SourceCatalog`` ``sky_centroid_err``,
    ``sky_centroid_ra_err``, ``sky_centroid_dec_err``, and the
    corresponding ``sky_centroid_win_*`` and ``sky_centroid_quad_*``
    properties providing the 1-sigma sky position errors in arcsec,
    computed by transporting the pixel centroid error covariance through
    the local WCS Jacobian. [#2399]

  - Added a ``SourceCatalog`` ``sky_orientation`` property providing
    the position angle on the sky of the source major axis, measured
    from North toward East, computed by transporting the pixel
    covariance matrix through the local WCS Jacobian. [#2430]

  - Added a bitwise quality-flag system for segmentation. A new public
    ``SEGMENTATION_FLAGS`` registry and ``decode_segmentation_flags``
    function were added. ``SegmentationImage`` objects now have a
    ``flags`` attribute with per-label flags, ``deblend_sources``
    records per-source deblending provenance flags, and
    ``SourceCatalog`` has a new ``flags`` attribute and default table
    column combining provenance and measurement flags, along with a
    ``decode_flags`` convenience method that returns a dictionary keyed
    by source label. [#2402]

  - Significantly improved the performance of the ``SourceCatalog``
    windowed centroids, quadratic centroids, Kron radii and photometry,
    ``flux_radius``, ``circular_photometry``, image moments,
    ``perimeter``, ``gini``, segment pixel statistics (e.g.,
    ``segment_flux``, ``segment_area``, ``area``, and ``min_value``),
    and the positions of the minimum and maximum pixel values (e.g.,
    ``min_value_index`` and ``max_value_xindex``),
    typically by factors of ~3-20 depending on the property, by
    computing all sources in a single call into compiled code. The
    ``flags`` attribute and the default ``to_table()`` output are about
    5 times faster for large catalogs. No property displays a progress
    bar anymore (see the ``progress_bar`` deprecation under API
    Changes). [#2406, #2446, #2447]

  - Added an ``n_threads`` keyword to ``SourceCatalog`` to compute
    the compiled per-source measurements (the isophotal moments and
    their errors, the segment pixel statistics, the windowed and
    quadratic centroids, ``perimeter``, the Kron radii and photometry,
    ``circular_photometry``, and ``flux_radius``), and thus every
    property derived from them, using multiple threads. The sources
    are divided into chunks that are processed concurrently, producing
    results identical to the single-threaded computation. [#2407]

  - Significantly improved the performance of source deblending in
    ``deblend_sources`` and ``SourceFinder``, producing identical
    results. The multithreshold watershed markers are now built by
    compiled code. Deblending is typically ~7-30 times faster, both for
    fields of many small blended sources and for large segments with
    many markers. [#2408, #2413, #2463]

  - Added an ``n_threads`` keyword to ``deblend_sources`` and
    ``SourceFinder`` to deblend the sources using multiple threads.
    The sources are divided into chunks and processed concurrently,
    producing results identical to the single-threaded computation. Each
    chunk is deblended by a few compiled calls that release the GIL, so
    multithreading speeds up deblending for fields of many small sources
    as well as for large sources. [#2409, #2413]

  - Added a ``contrast_method`` keyword to ``deblend_sources`` and
    ``SourceFinder`` to select the flux used by the deblending contrast
    criterion. The default of `None` currently resolves to ``'basin'``,
    which preserves the existing behavior (the fraction is the total
    flux in the source's watershed basin, with iterative removal of
    below-contrast basins), and may change to ``'saddle'`` in version
    4.0. The new ``'saddle'`` method instead measures the flux a source
    holds above the saddle level where it separates from its neighbors.
    [#2411]

  - Added a ``release_cache`` method to ``SourceCatalog`` to free the
    cached full-image working arrays used by the compiled code. Working
    copies are made when the input image arrays do not have a common
    ``float32`` or ``float64`` dtype. [#2446]

  - Added ``centroid_win_fallback`` and ``centroid_quad_fallback``
    boolean properties to ``SourceCatalog`` that are `True` where the
    windowed or quadratic centroid was substituted by the isophotal
    centroid or peak pixel, or the value is NaN. [#2450]

  - Added a ``kron_radius_measured`` property to ``SourceCatalog`` that
    returns the measured unscaled Kron radius before the ``kron_params``
    minimum values are applied. [#2459]

  - Significantly improved the performance of creating a
    ``SegmentationImage`` and of its ``labels``, ``areas``, and
    ``slices`` attributes, producing identical results. They are now
    measured by compiled code in a single pass over the segmentation
    array. Creating a ``SegmentationImage`` and getting its slices is
    typically ~3-15 times faster, depending on the number of labels and
    the fraction of labeled pixels. [#2464]

- ``photutils.utils``

  - Added a new ``DeblendWarning`` class, a subclass of astropy's
    ``AstropyUserWarning``, which is raised by ``deblend_sources``
    when the deblending mode is changed to a fallback mode for one or
    more sources. [#2378]

  - Added a new ``PhotutilsDeprecationWarning`` class, a subclass
    of astropy's ``AstropyDeprecationWarning``, which is now used for
    all Photutils deprecation warnings. The class name identifies
    Photutils as the source of the warning. Existing warning filters for
    ``AstropyDeprecationWarning`` continue to match. [#2417]

  - Added ``compute_pixel_areas`` and ``compute_pixel_area_map``
    functions to compute the on-sky area of image pixels from a WCS,
    either at an array of positions or for every pixel in an image. The
    map is interpolated from a coarse grid by default, or evaluated
    exactly at every pixel with ``interpolate=False``. [#2427, #2431]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed the local WCS Jacobian computation used by the aperture
    ``to_sky`` and ``to_pixel`` methods so that it is well-conditioned
    at the celestial poles and across the RA = 0/360 degree wraparound.
    [#2286]

  - Fixed ``RectangularAperture``, ``RectangularAnnulus``, and their
    sky counterparts to use the SVD-based ellipse ``to_sky`` and
    ``to_pixel`` conversions so that they round-trip correctly with a
    sheared WCS. [#2286]

  - Fixed the aperture ``to_sky`` and ``to_pixel`` conversions for
    elliptical and rectangular apertures (and their annulus variants)
    so that the orientation is correct for a WCS with a flipped parity
    (e.g., North down, East left). Previously, such apertures were
    mirrored about the x-axis. [#2288]

  - Fixed ``CircularAnnulus``, ``EllipticalAnnulus``, and
    ``RectangularAnnulus`` overlap masks so that pixel fractions are
    never negative. Previously, boundary pixels could contain tiny
    negative values (of order the floating-point epsilon) from
    subtracting the inner and outer overlaps. [#2314]

  - Fixed a corner case in ``ApertureStats`` where ``sum_aper_area``
    was NaN while ``sum`` was finite. When all pixels selected by the
    "center" method are masked but unmasked boundary pixels still have
    nonzero ``sum_method`` overlap fractions, the fractional area of
    those pixels is now returned, consistent with ``sum``. [#2314]

  - Fixed the aperture photometry so that the returned flux errors
    always have the same length as the fluxes when ``error`` is
    not input. Previously, an all-NaN error array was returned only
    for sources with no overlap with the data. [#2316]

  - Fixed the elliptical and rectangular apertures (and their annulus
    and sky variants) so that reassigning ``theta`` after construction
    updates the aperture geometry. Previously, the rotation angle was
    computed only once, so the bounding box, aperture mask, and
    photometry silently continued to use the original angle. [#2348]

  - Fixed ``BoundingBox`` so that it can be used in a `set` or as a
    `dict` key. Defining ``__eq__`` without ``__hash__`` had left the
    class unhashable. [#2348]

  - Fixed ``PixelAperture.area_overlap`` so that it no longer modifies
    the data of the aperture mask it creates when a ``mask`` is input.
    [#2348]

  - Fixed the annulus apertures so that reassigning an inner or outer
    shape parameter after construction validates the inner < outer
    invariant. [#2362]

  - Fixed a thread-safety issue in ``ApertureStats`` by using a copy of
    the user's ``SigmaClip`` instance. [#2364]

  - Fixed the aperture photometry flux error propagation so that each
    pixel variance is weighted by the squared aperture overlap
    fraction. Previously, the linear overlap fraction was used,
    which overestimated the flux errors by a few percent for small
    apertures. This affects the flux errors from ``AperturePhotometry``,
    ``aperture_photometry``, and ``ApertureStats.sum_err``. The
    ``ApertureStats.error_sum_cutout`` values are now the pixel errors
    multiplied by the aperture mask weights, so their quadrature sum
    equals ``sum_err``. [#2398]

  - Fixed ``ApertureStats.error_sum_cutout`` being calculated in
    ``float32`` precision for a ``float32`` input ``error`` array. It is
    now calculated in ``float64``, as are all of the other statistics.
    [#2446]

  - Fixed the ``exact`` method of ``EllipticalAperture`` and
    ``EllipticalAnnulus`` (and their sky variants) returning incorrect
    overlap fractions, including values greater than 1, when a pixel
    edge is tangent to the ellipse or a pixel corner lies exactly on
    it. [#2497]

  - Fixed the ``ApertureStats`` ``centroid``, ``x_centroid``,
    ``y_centroid``, ``sky_centroid``, and ``sky_centroid_icrs``
    properties for an aperture whose bounding box extends beyond the
    left or bottom edge of the data. Previously, the centroid was offset
    by the size of the part of the bounding box outside of the data.
    [#2505]

  - Fixed the ``to_sky`` and ``to_pixel`` methods of the elliptical and
    rectangular annulus apertures raising a ``ValueError`` for a sheared
    WCS when the inner and outer shapes have different aspect ratios.
    The inner shape is now the converted outer shape scaled by the
    input inner-to-outer size ratios, which is always a valid annulus
    and is recovered exactly by the inverse conversion. [#2505]

  - Fixed ``aperture_photometry`` and ``PixelAperture.do_photometry``
    returning a sum of zero for an aperture whose bounding box overlaps
    the data but that has no weighted pixel inside the data. The sum is
    now NaN, the same as for an aperture whose bounding box does not
    overlap the data. [#2505]

  - Fixed ``ApertureStats`` raising an ``AttributeError`` for a
    ``regions.SkyRegion`` input without a ``wcs``. A ``ValueError``
    is now raised, the same as for a ``SkyAperture``. [#2505]

  - Fixed ``BoundingBox.intersection`` returning a ``BoundingBox`` with
    zero width or height for two bounding boxes that share only an edge
    or a corner. `None` is now returned. [#2505]

- ``photutils.background``

  - Fixed the ``exclude_percentile`` box-exclusion criterion in
    ``Background2D`` so that a box is excluded only if more than
    ``exclude_percentile`` percent of its pixels are masked, as
    documented. Previously, a box with exactly that percentage of masked
    pixels was excluded, and ``exclude_percentile=0`` excluded all
    boxes, even fully unmasked ones. [#2363]

  - ``Background2D`` now raises a clear ``TypeError`` if the input
    ``mask`` or ``coverage_mask`` is not a boolean array. Previously,
    a nonboolean ``coverage_mask`` raised a cryptic ``IndexError``
    (or could silently select the wrong pixels) when the background
    map was computed. [#2363]

  - Fixed ``BiweightLocationBackground`` and
    ``BiweightScaleBackgroundRMS`` raising an error for a scalar ``M``
    input, either for a Python scalar with ``axis=None`` or for any
    scalar with a positive integer ``axis``. [#2492]

  - Fixed ``LocalBackground`` so that nonfinite data values in the
    annulus are always excluded. Previously, they were kept (giving
    a nonfinite or NaN result) for a custom ``bkg_estimator`` or one
    with ``sigma_clip=None``, depending on the estimator type. [#2492]

- ``photutils.centroids``

  - Fixed ``centroid_quadratic`` to fit the quadratic in coordinates
    centered on the peak pixel, avoiding ill-conditioning at large pixel
    coordinates that could cause failures and spurious NaN results.
    [#2368]

  - Fixed the centroid functions using the masked values of an input
    ``MaskedArray`` that has a hard mask. [#2491]

  - Fixed ``centroid_2dg`` to raise a ``ValueError`` if the unmasked
    data are constant. Previously, constant data with a masked or
    nonfinite pixel was fit and a meaningless position was returned.
    [#2491]

  - ``centroid_quadratic`` and ``CentroidQuadratic`` now emit a warning
    whenever ``fit_boxsize`` is larger than the data and is reduced.
    Previously, no warning was emitted if the data size along the axis
    was odd. [#2491]

- ``photutils.datasets``

  - Fixed ``make_wcs`` so that the WCS ``pixel_shape`` attribute is
    set in (nx, ny) order. The WCS transformation itself was unaffected.
    [#2374]

  - Fixed ``make_model_image`` raising a ``ValueError`` for a source
    whose model bounding box ends exactly at the lower edge of the
    image. Such sources do not overlap the image and are now skipped.
    [#2484]

- ``photutils.detection``

  - Fixed ``DAOStarFinder`` and ``IRAFStarFinder`` ``orientation``
    output to return a value in the range (-90, 90] degrees instead
    of incorrectly wrapping it to [0, 360) degrees (which only ever
    produced values in the disjoint ranges [0, 90] and (270, 360)). This
    also makes it consistent with ``ApertureStats.orientation`` and
    ``SourceCatalog.orientation``. [#2317]

  - Fixed integer indexing of the star finder catalog classes when
    multidimensional per-source attributes (e.g., image moments or
    cutouts) had already been computed. Previously, the integer index
    dropped the leading source axis of those cached arrays, and
    accessing dependent properties on the indexed catalog raised an
    ``IndexError``. [#2377]

  - ``DAOStarFinder`` and ``IRAFStarFinder`` now raise a ``ValueError``
    if any input ``xycoords`` position is outside the bounds of the
    input data. [#2377]

  - Fixed ``IRAFStarFinder`` returning no sources when the kernel
    footprint covers the entire kernel array (e.g., ``fwhm`` values
    between about 4.45 and 4.7 with the default ``sigma_radius``).
    There are then no pixels to estimate the local sky, which was
    NaN for every source. As in IRAF ``starfind``, the sky is now the
    central data value minus the central convolved data value in that
    case. [#2492]

  - Fixed the ``DAOStarFinder`` and ``IRAFStarFinder`` centroids being
    offset when the input ``xycoords`` are not integers. The input
    positions are now rounded to the nearest pixel. [#2492]

  - Fixed the ``find_peaks`` ``min_separation`` keyword (also used by
    the star finder classes) so that the local region is a circle of
    that radius centered on each pixel. Previously, the region was
    larger than the circle for radii smaller than 2 pixels (e.g.,
    diagonal neighbors were suppressed for ``min_separation=1``) and
    was offset by half a pixel for most noninteger radii. Small radii
    are also faster. [#2493]

  - Fixed the ``DAOStarFinder`` ``flux`` to be the sum of the data
    values within the kernel footprint, as documented. Previously, it
    was the sum over the entire rectangular kernel array, which includes
    pixels beyond the truncation radius of the Gaussian kernel. The
    ``flux`` values are therefore smaller, the ``mag`` values are
    larger, and the sources selected by ``n_brightest`` may differ.
    [#2493]

  - Fixed ``find_peaks`` (and the star finder classes, which use it)
    so that masked pixels can no longer suppress nearby peaks within
    the local region. Masked pixels are now replaced by the minimum
    finite data value before peak detection, the same treatment already
    applied to NaN pixels. Previously, a masked pixel (e.g., a flagged
    cosmic ray or hot pixel) with a value larger than a nearby true peak
    prevented that peak from being detected. [#2377]

  - ``StarFinder`` now validates the input ``kernel`` values. The
    kernel must contain only finite values and have a positive
    maximum. [#2377]

  - Fixed the ``DAOStarFinder`` ``roundness1`` values for a non-square
    kernel, which can occur for an elliptical kernel (``ratio < 1``).
    As in DAOFIND, ``roundness1`` is now computed over the central
    square of the kernel array. Previously, it was computed over the
    entire rectangular kernel array. The sources selected by
    ``roundness_range`` may therefore differ for such kernels. Square
    kernels are not affected. [#2510]

  - ``DAOStarFinder`` now rejects sources whose centroid is outside
    of the image, as in DAOFIND. Such sources could previously be
    returned for peaks in the pixels at the image edges. [#2510]

  - ``IRAFStarFinder`` now rejects sources with fewer than 5 positive
    sky-subtracted pixels within the kernel footprint by default, as
    in IRAF's starfind. Previously, only 2 such pixels were required,
    so fewer faint sources may be returned. Set ``min_n_pixels=2`` to
    recover the previous behavior. [#2510]

  - ``IRAFStarFinder`` now rejects sources whose centroid is outside
    of the image, as in IRAF's starfind. [#2510]

- ``photutils.isophote``

  - Changed ``bool`` to ``bint`` in ``_ellipse_model.pyx`` to fix a
    compilation issue with Cython 3.1.x. [#2260]

  - Fixed spurious NumPy "Mean of empty slice" and related warnings
    raised during isophote fitting when a trial or failed isophote has
    an elliptical path that falls entirely (or largely) outside the
    image. [#2283]

  - Fixed ``EllipseSample`` not resetting ``EllipseGeometry`` cached
    attributes when overriding ``sma``. [#2280]

  - Fixed a compilation issue in ``_ellipse_model.pyx`` with Cython
    3.3, which no longer allows tuples of typed memoryviews. [#2404]

  - Fixed an issue when fitting isophotes with the
    ``'nearest_neighbor'`` integration mode. At small semimajor axes,
    nearest-neighbor sampling could measure a local intensity gradient
    of exactly zero, and the resulting division by zero corrupted the
    ellipse geometry. [#2405]

- ``photutils.morphology``

  - Fixed ``data_properties`` so that a ``background`` input with
    units is preserved. Previously, the units were stripped, and a
    confusing units-mismatch error was raised when ``data`` was a
    ``Quantity``. [#2370]

  - Fixed ``data_properties`` and ``gini`` to use the mask of a
    ``numpy.ma.MaskedArray`` input. Previously, the mask was ignored
    and the masked values were included in the calculations. [#2499]

- ``photutils.profiles``

  - Fixed ``RadialProfile.data_profile`` so that its values are always
    consistent with the current profile normalization. Previously, if
    ``normalize`` was called before ``data_profile`` was first accessed,
    the raw (unnormalized) values were returned, and a subsequent
    ``unnormalize`` call then incorrectly multiplied those raw values by
    the normalization. [#2371]

  - Fixed ``RadialProfile.data_profile`` to return a ``Quantity``
    when the input data is a ``Quantity``, consistent with the
    ``profile`` attribute. [#2371]

  - Fixed the ``RadialProfile`` ``data_radius`` and ``data_profile``
    attributes so that pixels whose centers lie exactly at the maximum
    input radius are included on all sides of the center. Previously,
    such pixels were excluded on the upper-x and upper-y sides of the
    center. [#2371]

  - Fixed the profile ``plot`` method so that the y-axis label no
    longer includes the data unit after the profile has been normalized
    (a normalized profile is dimensionless). [#2371]

  - Fixed the ``RadialProfile`` ``gaussian_fit`` and ``moffat_fit``
    attributes for ``Quantity`` input data. Previously, a ``UnitsError``
    was raised for an unnormalized profile and the model amplitude had
    inverse data units for a normalized profile. [#2494]

  - The profile classes now raise a ``ValueError`` for an invalid
    ``method`` or ``subpixels`` value, or for ``data`` that is not 2D,
    when the class is created. Previously, the error was raised only
    when the profile was first computed. [#2494]

  - The profile ``normalize`` method now emits a warning and leaves
    the profile unchanged when the maximum or sum of the profile is
    negative. Previously, the profile was divided by the negative
    value, which reversed its sign. [#2494]

  - The ``RadialProfile`` ``data_radius`` and ``data_profile``
    attributes now exclude pixels whose centers lie inside the minimum
    input radius, consistent with the binned profile. Previously, only
    the maximum input radius was applied. [#2494]

  - A ``Quantity`` ``radii`` (or ``half_sizes``) input to the profile
    classes now raises a ``TypeError``. Previously, the units were
    silently dropped. [#2371]

  - The ``profile_error`` values of the profile classes are now
    slightly smaller because the aperture photometry flux error
    propagation now weights each pixel variance by the squared aperture
    overlap fraction. [#2398]

- ``photutils.psf``

  - Fixed a bug where evaluating an ``AiryDiskPSF`` model with an
    array-valued ``flux`` at input coordinates with fewer dimensions
    than the ``flux`` array raised a ``ValueError``. [#2473]

  - Fixed a bug where calling ``PSFPhotometry`` with an ``init_params``
    table containing a ``group_id`` column permanently disabled the
    grouper for all subsequent calls on the same instance. [#2383]

  - Fixed a bug where nonfinite data values were not merged into a
    user-provided mask, causing fit failures in ``fit_2dgaussian``,
    ``fit_fwhm``, and ``PSFPhotometry``. [#2383]

  - Fixed a bug where grouped fits could silently reuse a stale
    cached flat-model class when multiple PSF models of the same class
    (e.g., two different ``ImagePSF`` models) were used, producing
    incorrect photometry. The flat-model class cache is now stored per
    fitter instance. [#2384]

  - Fixed a bug where PSF model parameter bounds were not applied in
    grouped fits, so grouped fits were unconstrained where single-source
    fits were constrained. The bounds are now also propagated back to
    the fitted models, so the ``PARAMETER_NEAR_BOUND`` flag is now set
    for grouped sources. [#2384]

  - Fixed a bug where ``PSFPhotometry`` raised an error for
    integer-dtype data when a ``local_bkg`` column was provided. [#2384]

  - An ``init_params`` table column that has a unit attribute (e.g.,
    from a ``Table`` instead of a ``QTable``) is now converted to the
    data unit instead of raising an error claiming the column has no
    units. The error message for a truly unitless column now suggests
    using a ``Quantity`` column. [#2384]

  - Fixed a bug where ``EPSFBuilder`` rejected all ``LinkedEPSFStar``
    inputs as invalid stars, a regression introduced in version 3.0.
    [#2385]

  - Fixed a bug where the ``EPSFBuilder`` star exclusion warning
    raised a ``TypeError`` for stars with the default (`None`) or
    string ``id_label`` values. The warning message now always
    reports the flat star index and includes the id label when
    available. [#2385]

  - Fixed a bug where the ``EPSFStar`` ``slices`` and ``bbox``
    attributes were transposed for nonsquare cutouts. [#2386]

  - Fixed a bug where the ePSF building flux renormalization used
    stale cached values, so every iteration normalized the star data
    with the first-iteration flux instead of the updated fitted flux.
    [#2386]

  - Fixed a bug where the ``n_pixels_fit`` results column leaked
    into the tables returned by the ``PSFPhotometry``
    ``results_to_init_params`` and ``results_to_model_params``
    methods (as ``n_pixels_init`` and ``n_pixels`` columns) and into
    the deprecated ``fit_params`` table. [#2387]

  - ``PSFPhotometry`` now raises a ``ValueError`` if the
    ``init_params`` table contains duplicate ``id`` values.
    Previously, duplicate ids silently produced a results table with
    extra mispaired rows. [#2387]

  - Fixed a bug where ``PSFPhotometry.finder_results`` retained the
    results from a previous call when a subsequent call provided
    ``init_params`` (so the finder was not used). [#2387]

  - ``PSFPhotometry`` now raises a ``ValueError`` if the
    ``init_params`` table has no rows. [#2387]

  - Fixed a bug where the ``PSFPhotometry`` ``fit_info`` list was
    not reordered to match the results table when the ``init_params``
    table was not sorted by the ``id`` column. [#2387]

  - Fixed a bug where the ``reduced_chi2`` calculation emitted a
    divide-by-zero warning when the number of fit pixels equaled the
    number of fit parameters. NaN is now returned without a warning
    when there are no degrees of freedom. [#2387]

  - The ``PSFPhotometry`` ``group_warning_threshold`` keyword is now
    validated to be a positive integer. [#2387]

  - Fixed a bug where ``IterativePSFPhotometry`` with ``mode='all'``
    raised an error when an earlier iteration produced a source with
    nonfinite fit results. Such sources are now dropped from later
    iterations. [#2387]

  - Fixed a bug where ``IterativePSFPhotometry`` with ``mode='all'``
    did not carry the local background values into iterations after
    the first, so sources were refit with a local background of
    zero. [#2387]

  - Fixed a bug where a callable ``finder`` returning a zero-row
    table caused an error in ``IterativePSFPhotometry``. The
    iteration now stops cleanly. [#2387]

  - Fixed a bug where the ``IterativePSFPhotometry``
    ``make_model_image`` and ``make_residual_image`` methods raised a
    confusing error after a run in which no sources were detected.
    They now raise a clear ``ValueError``. [#2387]

  - The ``IterativePSFPhotometry`` ``sub_shape`` keyword is now
    validated at initialization to have odd, positive values,
    matching the documented requirement. The ``maxiters`` keyword
    validation now also rejects nonnumeric and boolean inputs.
    [#2387]

  - Fixed a bug where the ``GaussianPSF`` and ``GaussianPRF`` bounding
    boxes treated a float ``theta`` value (in degrees) as radians,
    producing incorrect bounding-box extents for rotated models.
    [#2388]

  - Fixed a bug where ``AiryDiskPSF`` returned the peak value instead
    of NaN for NaN input coordinates. [#2388]

  - Fixed the default lower bound of the ``MoffatPSF`` ``beta``
    parameter, which rounded to exactly 1.0 instead of being strictly
    greater than 1. [#2388]

  - ``CircularGaussianPSF`` and ``CircularGaussianPRF`` now raise a
    ``UnitsError`` during fitting when the x and y inputs have
    different units, consistent with the other Gaussian models.
    [#2388]

  - Fixed the normalization prefactor shown in the ``AiryDiskPSF``
    docstring and documented that the rotated ``GaussianPRF`` pixel
    integration is performed along the rotated principal axes of the
    Gaussian. [#2388]

  - Fixed ``stdpsf_reader`` and ``STDPSFGrid`` to accept an
    already-open ``astropy.io.fits.HDUList`` or file object. Such
    inputs were previously accepted by the low-level reader but then
    raised a ``TypeError`` when parsing the metadata. [#2347, #2388]

  - Fixed ``webbpsf_reader`` to correctly read files containing a
    single 2D PSF. The data was previously reshaped with the new axis
    in the wrong position, raising a ``ValueError``. [#2388]

  - ``GriddedPSFModel`` now raises a ``ValueError`` if ``grid_xypos``
    contains duplicate positions. Previously, duplicate positions
    could silently produce an invalid grid. [#2388]

  - Fixed ``GriddedPSFModel.copy`` so that the copy has its own
    ``meta`` dictionary. Previously, setting the ``oversampling`` on a
    copy also changed the ``meta`` dictionary of the original model.
    [#2388]

  - Fixed ``plot_grid`` for integer-dtype ePSF grids, which raised a
    casting error with ``deltas=True`` or ``peak_norm=True``. Also,
    with both ``deltas=True`` and ``peak_norm=True``, the differences
    are now normalized by the average ePSF peak, as documented, instead
    of the maximum difference value. [#2388]

  - Fixed ``GriddedPSFModel.evaluate`` and ``ImagePSF.evaluate`` to
    accept scalar coordinates when called directly. [#2388]

  - Fixed ``GriddedPSFModel.read`` to raise the standard format
    identification error for a corrupt file with a FITS extension
    instead of an ``OSError``. [#2388]

  - Fixed a bug where ``SourceGrouper`` raised an error for scalar
    x and y inputs when ``return_groups_object=True``. 2D coordinate
    arrays now raise a clear ``ValueError``, and ``SourceGroups`` now
    validates that the input coordinates are finite. [#2389]

  - Fixed a bug where the interpolation of masked pixels in ePSF
    building raised an error for integer-dtype star data. The
    interpolation is now always performed in float. [#2389]

  - Fixed a bug in ``make_psf_model_image`` where the ``flux``
    keyword was silently ignored for models whose flux parameter has
    a different name (e.g., models output from ``make_psf_model``).
    The keyword is now mapped to the model's flux parameter name.
    [#2389]

  - Fixed a bug where the ``EPSFStars`` star counts and flat star
    list were stale after deleting a star from the container. [#2390]

  - Fixed a bug where ``extract_stars`` could modify a user-supplied
    weights uncertainty array when masking pixels. [#2390]

  - ``extract_stars`` no longer requires every input image to have a
    WCS when multiple catalogs are input. A WCS is now required only
    for images whose catalog provides only sky coordinates. [#2390]

  - ``EPSFStar`` now raises a ``TypeError`` for ``Quantity`` input
    data. Previously, ``Quantity`` data produced confusing downstream
    errors. [#2390]

  - Fixed a bug where an even ``EPSFBuilder`` ``shape`` value raised
    an error instead of being made odd by adding one (with a
    warning), as documented. [#2390]

  - Fixed the ``EPSFBuilder`` minimum-shape validation to match the
    automatically derived ePSF shape. Previously, a ``shape`` equal
    to the derived shape could be rejected as too small when the
    star size times the oversampling factor was odd. [#2390]

  - ``EPSFBuilder`` now raises a ``ValueError`` if the initial ePSF
    model passed to ``build_epsf`` has an oversampling that does not
    match the builder oversampling. [#2390]

  - Fixed a bug where a fitter that raised a ``TypeError`` during
    ePSF fitting was silently retried without weights. Whether the
    fitter supports weights is now determined from its call
    signature. [#2390]

  - Fixed a bug where the ``make_model_image`` and
    ``make_residual_image`` methods raised an error with
    ``include_local_bkg=True`` when no local background values were
    available. The local background is now treated as zero. [#2391]

  - Fixed a bug where the initial flux estimates in
    ``fit_2dgaussian`` and ``fit_fwhm`` included pixels masked by the
    ``mask`` keyword, corrupting the fit starting point. [#2395]

  - Fixed a bug where interpolating missing data during ePSF
    building raised a ``QhullError`` when fewer than three valid
    pixels remained or all valid pixels were collinear.
    Nearest-neighbor interpolation is now used as a fallback. [#2395]

  - Fixed a bug where the ``parameter_near_bound`` flag (bit 32) was
    only set for bounds applied via the ``xy_bounds`` keyword. The
    flag is now set when any fitted parameter is very close to its
    bounds, including bounds set directly on the PSF model. [#2395]

  - ``AiryDiskPSF`` now evaluates to zero at infinite radial
    distance, matching the other PSF models. Previously, it returned
    NaN. [#2395]

  - Fixed the ``CircularGaussianPSF.fit_deriv`` partial derivative with
    respect to ``fwhm``. This affected only fits in which the ``fwhm``
    parameter was unfixed. [#2347]

  - Fixed ``ImagePSF`` to discard its cached interpolator when the
    ``data`` attribute is set. Previously, assigning a new image to an
    existing model silently continued to evaluate the old image. The
    ``data`` and ``oversampling`` attributes are now also validated
    when set, not only when the model is created. [#2347]

  - Fixed the ``GriddedPSFModel.origin`` attribute, which returned a
    three-element array instead of the documented ``(x, y)`` pair. The
    spurious third element was derived from the number of ePSFs in the
    grid. Model evaluation was unaffected because it used only the first
    two elements. [#2347]

  - Fixed the ``filter`` metadata parsed from the filename when reading
    a gzipped STDPSF file (e.g., ``.fits.gz``). The file extension was
    not removed, so the filter name included the extension. [#2347]

  - Fixed ``webbpsf_reader`` to swap the ``DET_YX{i}`` FITS header
    values when defining ``grid_xypos``. The reference ePSFs were
    previously swapped to the wrong detector positions for any grid whose
    x and y positions differ. [#2347]

  - Fixed ``SourceGroups.plot`` to sample a user-supplied colormap over
    its full range. Previously the colormap was indexed by the group
    number, which gave nearly identical colors for every group (and
    raised an ``IndexError`` for more than 256 groups). [#2347]

  - Fixed the ``plot_grid`` title when the instrument, detector, or
    filter metadata is missing. The missing values left stray spaces in
    the title. [#2347]

  - Fixed an all-zero row and column at one edge of the ePSF built by
    ``EPSFBuilder``. The recentering step shifts the ePSF with its
    spline, and the edge that moved outside the grid was filled with
    zero instead of being extrapolated. [#2418]

  - Fixed a checkerboard pattern in ePSFs built by ``EPSFBuilder``
    with ``oversampling`` greater than one from heterogeneous or
    contaminated stars. Each star pixel residual is now deposited on the
    oversampled grid points within 0.375 pixel (and at least one grid
    spacing) of the pixel center, so that every star contributes to both
    parities of the grid regardless of its subpixel phase, and structure
    that repeats with a period of about one input pixel or shorter is
    removed from the ePSF in each iteration. A warning is now emitted
    if the subpixel phases of the fitted star centers are strongly
    nonuniform, which indicates biased star centers. [#2419, #2465]

  - Fixed a bug where ``EPSFBuilder`` raised ``NonFiniteValueError``
    when a star cutout contained a nonfinite (e.g., NaN) pixel inside
    the fitting region. A star whose fitting region is fully masked is
    now treated as a fit failure instead of raising an error. [#2423]

  - Fixed the ``copy`` methods of ``ImagePSF`` and ``GriddedPSFModel``
    so that the copies no longer share the parameter array, the
    constraints, and the constraints cache that astropy keeps on each
    model instance. Copies fitted at the same time in several threads
    interfered with each other. The parameters of a copy now also
    refer to the copy instead of the original model. [#2453]

  - ``GriddedPSFModel`` now computes the bilinear interpolation weights
    of the grid PSFs in double precision when ``grid_xypos`` has
    a single-precision dtype. The weights were computed in single
    precision, which limited the model values to about 8 significant
    digits. [#2455]

  - Fixed ``PSFPhotometry``, ``IterativePSFPhotometry``, and
    ``extract_stars`` raising a ``ValueError`` for a source whose fit
    region or cutout ends exactly at the lower edge of the image. Such
    sources do not overlap the image and are now flagged or skipped.
    [#2484]

  - Fixed ``PSFPhotometry`` and ``IterativePSFPhotometry`` returning
    zero for the fixed model parameters of grouped sources. [#2508]

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now raise a
    ``ValueError`` with a clear message if all the parameters of the
    PSF model are fixed. [#2508]

  - The ``qfit`` and ``cfit`` values of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` are now ``0.0`` instead of ``-0.0`` for
    an exact fit. [#2509]

  - Fixed ``LinkedEPSFStar.constrain_centers`` computing wrong star
    centers for a WCS whose latitude axis comes first (e.g., ``CTYPE1 =
    'DEC--TAN'``). [#2508]

  - Fixed ``extract_stars`` raising a ``TypeError`` for an ``NDData``
    uncertainty that cannot be converted to a standard deviation (e.g.,
    ``UnknownUncertainty``, which ``NDData`` creates for a plain array).
    Such an uncertainty is now assumed to be a standard deviation.
    [#2508]

  - Fixed ``stdpsf_reader`` setting the ``instrument`` and instrument
    detector name in the ``meta`` of the returned ``GriddedPSFModel``
    only when a ``detector_id`` was input. For a file with a single
    detector, the metadata no longer depends on ``detector_id``, and
    ``meta['detector']`` is now the detector name (e.g., ``'A1'``)
    instead of the filename field (e.g., ``'NRCA1'``). ``STDPSFGrid``
    sets the same metadata. [#2508]

  - Fixed ``fit_2dgaussian`` and ``fit_fwhm`` raising a
    ``NoOverlapError`` for a position whose fit region lies completely
    outside the image. Such a source is now flagged in the
    ``fit_2dgaussian`` results and has a NaN ``fit_fwhm`` value.
    [#2508]

  - Fixed the aperture-based initial flux of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` when a local background is used. The
    per-pixel ``local_bkg`` value was subtracted once from the aperture
    sum. It is now multiplied by the aperture area first. For sources
    found in a later iteration of ``IterativePSFPhotometry`` with
    ``mode='all'``, the local background was not subtracted at all.
    Only the initial guess (the ``flux_init`` column) changes. [#2508]

- ``photutils.psf_matching``

  - ``make_wiener_kernel`` now validates a custom ``penalty`` array.
    It must be 2D with odd dimensions in both axes, contain only finite
    values, and not be all zeros. [#2372]

  - ``make_kernel`` and ``make_wiener_kernel`` now raise a
    ``ValueError`` if the computed kernel contains nonfinite values,
    which can occur when the Fourier-space denominator is zero at
    frequencies where the numerator is also zero. [#2372]

  - ``make_wiener_kernel`` now raises a ``ValueError`` stating that
    ``regularization`` must be positive when it is NaN. Previously, an
    unrelated error about a nonfinite kernel was raised. [#2494]

  - Fixed the window classes for nonsquare shapes. The window radii
    are now defined relative to the size of the array along each axis,
    so the window is elliptical instead of circular. Previously, a
    window passed to ``make_kernel`` or ``make_wiener_kernel`` with
    nonsquare PSFs cut off lower spatial frequencies along the longer
    axis, which made the matching kernel too narrow along that axis.
    Windows for square shapes are unchanged. [#2495]

  - Fixed ``resize_psf`` to return a PSF with the requested pixel
    scale. The output pixel scale was ``input_pixel_scale * (n_in - 1) /
    (n_out - 1)``, where ``n_in`` and ``n_out`` are the input and output
    sizes, which made the resized PSF too broad or too narrow by up to
    several percent. The output size is now the largest odd size for
    which the output grid lies within the outermost pixel centers of
    the input PSF, which can be smaller than before. [#2474]

  - ``resize_psf`` now raises a ``ValueError`` if ``order`` is not an
    integer from 0 to 5. The exception was a ``RuntimeError`` or a
    ``TypeError``, depending on the value. [#2508]

- ``photutils.segmentation``

  - Fixed ``SourceCatalog.orientation`` to return a value in the range
    (-90, 90] degrees instead of incorrectly wrapping it to [0, 360)
    degrees (which only ever produced values in the disjoint ranges
    [0, 90] and (270, 360)). This also makes it consistent with
    ``ApertureStats.orientation``. [#2317]

  - ``SegmentationImage.remove_border_labels`` now raises a
    ``ValueError`` for nonpositive ``border_width`` values. Previously,
    ``border_width=0`` (and negative widths) silently removed every
    label because the entire array was treated as the border region.
    [#2378]

  - Fixed ``SourceCatalog`` slicing so that the sliced catalog no
    longer shares its custom-properties list (and other mutable
    containers, such as ``meta``) with the parent catalog. [#2378]

  - Fixed ``SourceCatalog.segment_flux`` so that the local-background
    subtraction uses the number of unmasked pixels actually summed.
    Previously, with a ``detection_catalog`` input and a different mask,
    the local background was multiplied by the detection catalog's
    ``area``, oversubtracting the background. [#2378]

  - ``deblend_sources`` with ``contrast=1`` (no deblending) now
    honors ``relabel=True``, relabeling nonconsecutive input labels
    like every other code path. [#2378]

  - ``SourceCatalog.add_property`` now raises a ``ValueError`` for
    names of built-in methods (e.g., ``to_table``). [#2378]

  - Fixed the ``SourceCatalog`` ``kron_flux_err`` and
    ``circular_photometry`` flux errors so that each pixel variance is
    weighted by the squared aperture overlap fraction. [#2398]

  - Fixed ``SourceCatalog.background_centroid`` being calculated in
    ``float32`` precision for a ``float32`` input ``background`` array.
    It is now calculated in ``float64``, as are all of the other source
    properties. [#2446]

  - Fixed a crash in ``deblend_sources`` when the input
    ``SegmentationImage`` has a ``uint64`` data type. [#2462]

  - Fixed ``SegmentationImage`` and ``deblend_sources`` running out of
    memory for a 2D segmentation image with very large label values
    (e.g., ``2**40``). The ``slices``, ``bbox``, and ``segments``
    attributes, the ``relabel_consecutive``, ``reassign_labels``,
    ``keep_labels``, and ``remove_labels`` methods, and the relabeling
    in ``deblend_sources`` allocated memory in proportion to the largest
    label value. They now use memory in proportion to the number of
    labels. [#2464]

  - Fixed a ``ValueError`` when getting the ``slices`` attribute of a
    zero-size ``SegmentationImage``. An empty list is now returned.
    [#2464]

  - Fixed the ``SourceCatalog`` ``sky_bbox_ul``, ``sky_bbox_lr``, and
    ``sky_bbox_ur`` properties, which were one pixel beyond the
    bounding box along its upper and right edges. [#2502]

  - Fixed ``SourceCatalog.select_label`` and ``select_labels``
    returning the wrong source or raising an ``IndexError`` for a label
    that is in the segmentation image but not in a sliced catalog. A
    ``ValueError`` is now raised. [#2503]

  - Fixed ``SourceCatalog.flux_radius`` returning the radii of the
    ``detection_catalog`` when one was input. The radius is now
    measured in the catalog ``data`` as a fraction of its own Kron
    flux. [#2503]

  - Fixed the ``SourceCatalog`` quadratic centroid setting the pixels
    of its 3x3 fitting box that are outside of the source segment to
    zero, which biased the centroid of a source whose peak pixel is
    next to the edge of its segment. The unmasked pixels of the box,
    including the pixels of neighboring sources, are now fit with their
    ``data`` values. [#2503]

  - Fixed the Kron flags and flux error of a ``SourceCatalog`` source
    that is completely masked in the catalog but not in its
    ``detection_catalog``. Its ``kron_flux_err`` is now NaN and the
    ``kron_undefined`` flag is set instead of ``kron_non_finite_data``.
    [#2503]

  - Fixed the ``SegmentationImage`` ``deblended_labels``,
    ``deblended_label_to_parent``, and ``parent_to_deblended_labels``
    attributes keeping removed deblended labels as label 0 and listing
    merged deblended labels more than once. A label merged from the
    deblended labels of more than one parent is kept under each of its
    parents. [#2503]

  - Fixed ``deblend_sources`` with the ``'basin'`` contrast method
    including NaN pixels in the flux of a deblended source, which made
    that flux NaN and changed which sources passed the contrast
    criterion. [#2503]

  - Fixed ``deblend_sources`` with ``contrast=1`` (no deblending)
    returning the ``info``, ``flags``, and deblended labels of an input
    segmentation image that was itself deblended, and not validating
    the input ``labels``. [#2503]

- ``photutils.utils``

  - Fixed a thread-safety issue in ``ImageDepth`` by using a copy of the
    user's ``SigmaClip`` instance. [#2364]

  - Fixed the ``orientation`` and ``sky_orientation`` properties of
    ``SourceCatalog`` and ``ApertureStats`` returning -90 degrees,
    outside of the documented (-90, 90] range, for a source with a
    negative-zero covariance. [#2500]

  - Fixed ``ImageDepth`` so that repeated calls on the same instance
    no longer accumulate the ``fluxes`` attribute across calls. The
    result attributes now always reflect only the most recent call.
    [#2375]

  - Fixed a crash in ``calc_total_error`` when the input ``data`` array
    has an integer data type. [#2375]

  - The local WCS Jacobians and pixel scales used by the aperture
    ``to_sky`` and ``to_pixel`` methods and by the ``SourceCatalog`` sky
    position errors are now computed with central finite differences
    (half a pixel on either side of the position) instead of one-sided
    1-pixel differences. [#2425]

  - The WCS helper functions now evaluate a ``gwcs`` transform with its
    bounding box disabled. Previously, sources within half a pixel of
    the array edge received NaN Jacobians and pixel scales because the
    finite-difference offsets fell outside the bounding box. [#2425]

  - Fixed ``CutoutImage`` raising a ``ValueError`` instead of a
    ``NoOverlapError`` when ``shape`` is a NumPy array and the cutout
    ends exactly at the lower edge of the data. [#2484]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - The ``PixelAperture.do_photometry`` method is now deprecated and
    will be removed in version 4.0. Use the new ``AperturePhotometry``
    class instead. [#2324, #2328]

  - The ``ApertureStats`` ``inertia_tensor`` property is deprecated and will
    be removed in version 4.0. It carries no information beyond the
    ``covariance`` matrix. [#2500]

  - The default ``ApertureStats.to_table()`` columns now include a
    ``'flags'`` column. [#2327, #2379]

  - The ``ApertureStats.ids`` attribute is now deprecated and will
    be removed in version 4.0. Use the ``ApertureStats.id`` attribute
    instead. [#2331]

  - The ``ApertureStats.n_apertures`` attribute is now deprecated
    and will be removed in version 4.0. Use the new
    ``ApertureStats.n_positions`` attribute instead, which matches
    ``AperturePhotometry.n_positions``. [#2362]

  - ``AperturePhotometry`` and ``ApertureStats`` now validate the
    ``method``/``sum_method`` and ``subpixels`` keywords when the
    object is created instead of when a measured attribute is first
    accessed. [#2348]

  - ``ApertureStats`` now stores the ``segmentation_image``,
    ``labels``, and ``mask_method`` inputs as public attributes,
    matching ``AperturePhotometry``. [#2348]

  - The ``'aperture_photometry_args'`` metadata in the
    ``AperturePhotometry.to_table()`` output now also records the
    ``mask_method`` keyword. [#2348]

  - ``BoundingBox.__eq__`` now returns `NotImplemented` instead of
    raising a ``TypeError`` when the other object is not a
    ``BoundingBox``, so that comparing a ``BoundingBox`` to another
    type returns `False` rather than raising. [#2348]

  - The ``mask`` input to aperture photometry and the aperture
    ``area_overlap`` method must now be a boolean array (or `None`).
    [#2362]

  - The ``PixelAperture.plot`` method now returns a list of patches
    for scalar apertures, as documented, instead of a tuple. [#2362]

  - The ``to_pixel`` and ``to_sky`` methods of the circular apertures
    now use the geometric mean of the two singular values of the local
    WCS Jacobian (the square root of its absolute determinant) as the
    isotropic pixel scale for every WCS. The scale preserves the area
    of the mapped circle and inverts exactly, so a conversion to pixels
    and back returns the original radius. Previously, a distorted WCS
    or a ``gwcs`` used the arithmetic mean of the singular values, and
    an undistorted ``astropy.wcs.WCS`` used the geometric mean of the x
    and y pixel scales. The radii are unchanged for an undistorted WCS
    with orthogonal pixel axes. [#2425]

  - The ``ApertureStats`` ``covariance`` is now regularized by raising
    each eigenvalue to at least ``1/12`` pixel**2 instead of adding
    ``1/12`` to both diagonal elements when the determinant is below
    ``(1/12)**2``. Thin sources that are unresolved along only their
    minor axis are now regularized, the variance along a resolved axis
    is no longer inflated, and the result is continuous. This affects
    the covariance-derived shape properties of unresolved sources (those
    with the ``singular_covariance`` flag). An exactly thin tilted
    source, whose covariance determinant is zero apart from rounding, is
    now regularized instead of having NaN shape properties. [#2437]

- ``photutils.datasets``

  - The ``load_irac_psf`` and ``load_simulated_hst_star_image``
    functions are now deprecated and will be removed in version 4.0.
    [#2476]

  - ``make_model_image`` now also skips sources that have a
    nonfinite ``'local_bkg'`` value. Previously, a nonfinite local
    background was added to the source region, propagating NaN or
    inf values into the output image. [#2374]

  - ``make_model_image`` now determines the output image units
    up front from the parameter table column units, so the output
    units no longer depend on whether any sources are actually
    rendered (e.g., a zero-row table or sources that are skipped
    or do not overlap the image). [#2374]

  - ``make_model_image`` now validates the ``discretize_method``
    keyword and the values in a ``'model_shape'`` column (which must
    be finite and positive) up front with clear error messages.
    Previously, invalid values raised cryptic errors from within the
    source loop or silently rendered nothing. [#2374]

  - The ``make_model_image`` ``shape`` argument now also accepts a
    single integer, which is used for both dimensions, consistent
    with ``make_model_params``. [#2374]

  - The ``make_model_params`` output table now includes the creation
    date and photutils version metadata, consistent with
    ``make_random_models_table``. [#2374]

  - ``make_wcs`` with ``galactic=True`` now returns a WCS with a
    tangent (TAN) projection instead of a plate carree (CAR)
    projection, so that it is equivalent to the ``make_gwcs`` WCS.
    [#2499]

  - ``make_model_params`` now raises a ``ValueError`` if a keyword
    argument is named ``id`` or has the same name as ``x_name`` or
    ``y_name``, and ``make_random_models_table`` now raises a
    ``ValueError`` if ``param_ranges`` contains an ``'id'`` key.
    Previously, the ID or position column was silently replaced.
    [#2499]

  - ``make_model_image`` now raises a ``ValueError`` with a clear
    message if a ``params_table`` column has units and
    ``params_table`` is not a ``QTable``. [#2499]

- ``photutils.detection``

  - The ``repr`` and ``str`` output of ``StarFinderCatalogBase`` now
    labels the number of sources as ``n_sources`` instead of
    ``nsources`` for naming consistency. [#2338]

  - The star-finder cutout centers used for the shape and flux
    measurements now round half-integer pixel positions half away
    from zero instead of half to even, consistent with the rounding
    convention used elsewhere in photutils. [#2375]

  - The ``find_peaks`` ``min_separation`` keyword (also used by the
    star finder classes) now returns only one peak for pixels with
    identical values that are within ``min_separation`` of each other.
    A group of connected equal-valued peak pixels (e.g., a saturated
    star) is replaced by its pixel nearest to the centroid of the
    group, and only one of any remaining equal-valued peaks that
    are separated by ``min_separation`` or less is kept. All
    returned peaks are now separated by more than ``min_separation``
    pixels. Previously, all pixels that were tied for the maximum
    were returned. Use a circular ``footprint`` for the previous
    behavior. [#2506]

- ``photutils.geometry``

  - The ``circular_overlap_grid``, ``elliptical_overlap_grid``, and
    ``rectangular_overlap_grid`` functions now validate the
    ``use_exact`` and ``subpixels`` inputs, raising a ``ValueError``
    for values outside the documented ranges. [#2369]

- ``photutils.profiles``

  - The radius methods of the curve-of-growth classes
    (``calc_radius_at_ee`` of ``CurveOfGrowth`` and
    ``EllipticalCurveOfGrowth``, and ``calc_half_size_at_ee`` of
    ``EnsquaredCurveOfGrowth``) now return the smallest radius at
    which the interpolated profile reaches the given energy, for
    every energy in the profile range. They are now consistent with
    the energy methods (``calc_ee_at_radius`` and
    ``calc_ee_at_half_size``). Previously, they used only the part of
    a noisy profile before its first decrease, returned NaN for larger
    energies, and raised a ``ValueError`` if the profile did not
    increase at its smallest radii. [#2496]

  - The encircled energy methods of the curve-of-growth classes now
    return a ``Quantity`` when the input data has units, and the radius
    methods accept a ``Quantity`` energy. The encircled energy methods
    now raise a ``TypeError`` for a ``Quantity`` radius. Previously,
    its units were silently dropped. [#2496]

- ``photutils.psf``

  - The default ``recentering_func`` of ``EPSFBuilder`` is now
    ``centroid_symmetry`` instead of ``centroid_com``. The ePSF is
    centered on the point about which its core is most symmetric,
    which is the definition of Anderson 2016, instead of its center
    of mass. For an asymmetric PSF the star positions fit with the
    built ePSF change by a constant offset, up to about 0.1 pixel
    for undersampled space-telescope PSFs. The center of mass is
    still used if the symmetry center cannot be calculated, and a
    warning is emitted if the recentering box is too small for it. Use
    ``recentering_func=centroid_com`` for the previous behavior. [#2488]

  - The convergence of an ``EPSFBuilder`` build is now measured from
    the changes of the star centers relative to their median change,
    which must also be less than ``center_accuracy``. A change that
    is common to all the stars is a shift of the ePSF center, and
    one that is smaller than ``center_accuracy`` no longer delays
    the convergence. The ``final_center_accuracy`` attribute and the
    ``max_center_shift`` column of ``iteration_info`` are the relative
    changes, and the new ``common_center_shift`` column is the median
    change. [#2488]

  - ``GaussianPRF`` is now integrated exactly over the detector pixels
    for any rotation angle. Previously, the integration was performed
    along the rotated principal axes of the Gaussian, which was exact
    only for ``theta = 0``. The model values change for a rotated
    Gaussian with different x and y widths, by up to about 1% of the
    peak for a FWHM of 1 pixel. Such models are about four times slower
    to evaluate on a pixel grid. [#2471]

  - The ``PSFPhotometry.decode_flags`` and
    ``IterativePSFPhotometry.decode_flags`` methods now return a
    dictionary mapping each source id from the results table to its
    list of active flag names (or bit values), instead of a positional
    list of lists. This is a backward-incompatible change, made so that
    decoded flags can be looked up directly by source id (which may not
    be sequential when custom ids are input) and for consistency with
    the new aperture and segmentation ``decode_flags`` methods. The
    module-level ``decode_psf_flags`` function is unchanged and still
    returns lists. [#2400]

  - The ``make_psf_model`` function is now deprecated and will be
    removed in version 4.0. Use one of the PSF models provided by
    ``photutils.psf``, an ``ImagePSF`` made from the output of
    ``make_epsf_from_psf``, or a custom astropy ``Fittable2DModel``
    with ``x_0``, ``y_0``, and ``flux`` parameters instead. [#2478]

  - Defining a custom interpolator for ``ImagePSF``, either by
    overriding the ``interpolator`` attribute in a subclass or by
    assigning an interpolator to it on a model, is now deprecated and
    will be removed in version 4.0. A model with a custom interpolator
    calls it as before and does not use the compiled spline kernel.
    [#2456]

  - The ``EPSFBuildResult`` class returned by ``EPSFBuilder`` has been
    renamed to ``EPSFBuildResults``. The old ``EPSFBuildResult`` name is
    deprecated and will be removed in version 4.0. [#2326]

  - The default convergence criterion of ``EPSFBuilder`` has changed.
    The build now converges when at least 95% of the successfully
    fitted stars (the new ``converged_fraction`` keyword) have met the
    ``center_accuracy``, instead of all of them, so the same inputs
    may now stop after fewer iterations with ``converged=True``. Set
    ``converged_fraction=1.0`` for the previous behavior. [#2422]

  - The ``nxpsfs`` and ``nypsfs`` metadata keys of the
    ``GriddedPSFModel`` returned when reading a STDPSF file have been
    removed. They were redundant with the ``grid_shape`` attribute,
    which contains the same information as ``(nypsfs, nxpsfs)``.
    [#2344]

  - The ``'grid_shape'`` key has been removed from the
    ``GriddedPSFModel`` ``meta`` dictionary. Use the new
    ``GriddedPSFModel.grid_shape`` attribute instead. [#2360]

  - The ``grid_xypos``, ``oversampling``, and ``grid_shape`` keys have
    been removed from the ``STDPSFGrid`` ``meta`` dictionary. The
    ``meta`` dictionary now contains only the metadata parsed from the
    filename (e.g., ``STDPSF``, ``detector``, and ``filter``). Use the
    ``grid_xypos``, ``oversampling``, and ``grid_shape`` attributes
    instead. [#2344]

  - The ``STDPSFGrid`` ``grid_xypos`` attribute is now a ``numpy``
    array instead of a list, matching the ``GriddedPSFModel``
    attribute of the same name. The ``oversampling`` attribute is now
    a read-only property. [#2344]

  - The ``GriddedPSFModel`` ``meta`` dictionary now always stores
    ``'grid_xypos'`` as the sorted array of grid positions and
    ``'oversampling'`` as a normalized ``(y, x)`` tuple, so that both
    always match the attributes of the same name. Previously, these
    keys held the input values unchanged, which could differ from the
    attributes in ordering, type, or shape. [#2344]

  - The ``repr`` and ``str`` output of ``GriddedPSFModel``,
    ``ImagePSF``, and ``STDPSFGrid`` now show the oversampling as a
    tuple (e.g., ``(4, 4)``) instead of a list or ``numpy`` array. The
    ``STDPSFGrid`` output now labels the grid shape as ``Grid shape``
    instead of ``Grid_shape``. [#2344]

  - ``decode_psf_flags`` now raises a ``TypeError`` for boolean flag
    values instead of treating `True` as bit value 1. [#2375]

  - The ``EPSFBuilder`` ``coord_transformer`` attribute is now
    deprecated and will be removed in a future version. It is an
    internal helper object that was never intended to be public.
    [#2390]

  - ``EPSFBuilder`` now supports ``sigma_clip=None`` to disable sigma
    clipping when stacking the ePSF residuals, as its docstring
    already documented. [#2390]

  - The ``mask`` and ``error`` keywords of ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` now raise a ``ValueError`` when the
    input data is an ``NDData`` instance. Previously, they were
    silently ignored in favor of the ``NDData`` attributes.
    ``NDData`` input is now also documented in the ``__call__``
    docstrings. [#2395]

  - The error message raised for nonpositive or nonfinite ``error``
    values within a fit region now includes the location of the fit
    region. [#2395]

  - ``EPSFStars`` now explicitly supports array conversion (e.g.,
    ``np.asarray`` or passing it to matplotlib's ``imshow``). A
    container holding a single star (e.g., from indexing) converts to
    that star's 2D cutout, and a container holding multiple stars
    converts to a 3D stack of the cutouts. [#2395]

  - The default ``smoothing_kernel`` and ``fit_shape`` of
    ``EPSFBuilder`` are now ``'auto'``. The smoothing kernel is a
    least-squares quartic polynomial kernel whose width is the largest
    odd number of oversampled grid points that is not larger than 0.7
    times the FWHM of the ePSF (no smoothing below 5 grid points, i.e.,
    for fewer than about 7 grid points per FWHM), and the fitting
    box is twice the FWHM of the ePSF in detector pixels (at least 5
    pixels and at most the star cutout size). The FWHM is measured in
    each iteration along the narrowest axis of the ePSF. The previous
    fixed 5x5 ``'quartic'`` kernel (in oversampled grid points) and
    5-pixel fitting box (in detector pixels) were designed for HST
    images with an oversampling factor of 4. A fixed kernel oversmooths
    heavily undersampled ePSFs, and a fixed 5-pixel fitting box applied
    to a well-sampled star uses only its flat core, which biases
    the fitted centers and can prevent convergence. The previous
    behavior is available with ``smoothing_kernel='quartic'`` and
    ``fit_shape=5``. An invalid string value for either parameter now
    raises a ``ValueError``. [#2421, #2465]

  - The following PSF flags have been renamed, along with their
    uppercase constants: ``outside_bounds`` (bit 2) to
    ``position_outside_image``, ``negative_flux`` (bit 4)
    to ``non_positive_flux``, ``near_bound`` (bit 32) to
    ``parameter_near_bound``, and ``non_finite_localbkg`` (bit 2048) to
    ``non_finite_local_bkg``. The old names are deprecated and will be
    removed in version 4.0. ``decode_psf_flags`` now returns the new
    names. [#2450]

- ``photutils.segmentation``

  - The ``SourceCatalog`` ``inertia_tensor`` property is deprecated and will
    be removed in version 4.0. It carries no information beyond the
    ``covariance`` matrix. [#2500]

  - The deblending warning information stored by ``deblend_sources``
    in the returned ``SegmentationImage`` ``info`` dictionary has been
    restructured. The affected input labels are now stored as
    arrays directly under ``'non_positive_min_labels'`` and
    ``'too_many_markers_labels'`` keys. The nested ``info['warnings']``
    dictionary, including its ``'message'`` entries, has been removed.
    The emitted warning is now a ``DeblendWarning`` (a subclass of
    astropy's ``AstropyUserWarning``) instead of an
    ``AstropyUserWarning``.
    [#2378]

  - ``SegmentationImage`` now raises a ``TypeError`` for masked array
    input. [#2381]

  - The conditions for the ``SourceCatalog`` ``centroid_win`` fallback
    to the isophotal centroid have been expanded. The windowed centroid
    is reset when it has diverged far from the isophotal centroid and
    lies outside the 1-sigma ellipse, the total weighted flux is
    nonpositive, the windowed second-order moments are negative, or the
    windowed covariance determinant is negative. Previously, only the
    ellipse condition was applied. [#2397]

  - The ``SourceCatalog`` ``progress_bar`` keyword is now deprecated
    and will be removed in version 4.0. All property calculations
    are now computed for all sources at once in compiled code, so no
    progress bar is displayed and the keyword has no effect. [#2406]

  - The ``deblend_sources`` and ``SourceFinder`` ``progress_bar``
    and ``n_processes`` keywords are now deprecated and will be removed
    in version 4.0, and both keywords no longer have any effect.
    Deblending is now dominated by compiled code, so no progress bar is
    displayed, and the multiprocessing implementation has been removed
    because its process startup and data-pickling overheads made it
    slower than the serial implementation at any number of sources.
    [#2408]

  - The ``deblend_sources`` and ``SourceFinder`` deblending-mode
    fallback for sources with nonpositive minimum data values (used
    with ``mode='exponential'``, for which such sources are
    undefined) was changed from "linear" to "sinh". The sinh
    spacing keeps the threshold levels concentrated near the source
    minimum, recovering faint companions of bright sources that the
    linear spacing misses, so deblending results can change for the
    affected sources. The ``'non_positive_min_labels'`` info key and
    the ``deblend_non_positive_min`` flag are unchanged and continue to
    record the affected sources. [#2410]

  - ``detect_sources`` now emits an ``AstropyUserWarning`` if the
    ``threshold`` is negative or, for a threshold array, has any
    negative values. [#2429]

  - The ``SourceCatalog`` ``covariance`` is now regularized by raising
    each eigenvalue to at least ``1/12`` pixel**2 instead of adding
    ``1/12`` to both diagonal elements when the determinant is below
    ``(1/12)**2``. Thin sources that are unresolved along only their
    minor axis are now regularized, the variance along a resolved axis
    is no longer inflated, and the result is continuous. This affects
    the covariance-derived shape properties of unresolved sources (those
    with the ``singular_covariance`` flag) and the quantities that
    are derived from their shape, such as the Kron aperture and the
    windowed centroid and its errors. An exactly thin tilted source,
    whose covariance determinant is zero apart from rounding, is now
    regularized instead of having NaN shape properties. [#2437]

- ``photutils.utils``

  - The ``ImageDepth`` ``overlap_maxiters`` keyword is deprecated and
    will be removed in version 4.0. The keyword was unused and had no
    effect. [#2500]

  - The ``ShepardIDWInterpolator`` ``ncoords`` attribute has been
    renamed to ``n_coords``, consistent with the ``n_*`` naming used
    elsewhere in photutils. The old ``ncoords`` name is deprecated and
    will be removed in version 4.0. [#2346]

  - ``ImageDepth`` now creates a fresh random generator initialized
    with ``seed`` on every call instead of consuming a generator shared
    across calls. With a fixed seed, every call on the same instance now
    produces identical results. [#2375]

  - ``ShepardIDWInterpolator`` now returns a NumPy scalar for a
    single input position when ``n_neighbors=1``, consistent with the
    ``n_neighbors > 1`` case. Previously it returned a Python float.
    [#2375]

  - ``calc_total_error`` now returns an array whose dtype follows the
    NumPy type promotion of its floating-point ``data``, ``bkg_error``,
    and (array) ``effective_gain`` inputs, with a minimum of
    ``float32``. Previously the result was always ``float64``. For
    example, ``float32`` inputs now give a ``float32`` total error.
    Integer inputs still give a ``float64`` result, and the results
    for ``float64`` inputs are unchanged. A scalar ``effective_gain``
    is also no longer expanded to a full-size array, which reduces the
    memory used. [#2438]


3.0.0 (2026-04-17)
------------------

General
^^^^^^^

- The minimum required NumPy is now 2.0. [#2115]

- The minimum required SciPy is now 1.13. [#2121]

- The minimum required Matplotlib is now 3.9. [#2115]

- The minimum required scikit-image is now 0.23. [#2115]

- The minimum required Astropy is now 6.1.4. [#2130]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - The ``to_sky`` and ``to_pixel`` methods for all pixel and sky
    aperture types now use the local WCS Jacobian to accurately compute
    pixel scale factors and rotation angles. This correctly handles WCS
    with distortions (e.g., SIP polynomial corrections) and nonsquare
    pixels. [#2240]

- ``photutils.background``

  - Added a ``to_aperture`` method to ``LocalBackground``. [#2118]

- ``photutils.centroids``

  - Added a ``CentroidQuadratic`` class to provide an object-oriented
    interface to the ``centroid_quadratic`` function. [#2163, #2169]

- ``photutils.detection``

  - Added a public ``StarFinderCatalogBase`` class that provides
    a common base for the catalogs in the ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder`` classes. [#2149, #2201]

  - Added ``__repr__`` and ``__str__`` methods to ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder``. [#2201]

  - Significantly improved the performance of ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder`` by vectorizing cutout
    extraction and image moment computation. [#2201]

  - The ``threshold`` parameter in ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder`` now accepts a 2D array
    in addition to a scalar value, allowing for spatially varying
    detection thresholds. [#2202]

  - Added a ``scale_threshold`` parameter to ``DAOStarFinder``.
    When set to `False`, the input ``threshold`` is applied directly
    to the convolved data without the default kernel-based scaling.
    [#2202]

  - Added a ``min_separation`` keyword to ``find_peaks``. The
    implementation uses fast separable box filters and is approximately
    10-400x faster than using an explicit circular footprint with
    ``scipy.ndimage.maximum_filter`` (depending on the radius), while
    producing identical results. [#2246]

- ``photutils.profiles``

  - Added a ``EnsquaredCurveOfGrowth`` class to compute a curve of
    growth using concentric square apertures. [#2184]

  - Added a ``EllipticalCurveOfGrowth`` class to compute a curve of
    growth using concentric elliptical apertures with a fixed axis ratio
    and orientation. [#2184]

  - Added ``moffat_fit``, ``moffat_profile``, and ``moffat_fwhm``
    properties to ``RadialProfile`` for fitting a 1D Moffat model to the
    radial profile. [#2185]

- ``photutils.psf``

  - Added a ``SourceGroups`` class that stores the results of grouping
    sources and provides methods to analyze and plot the groupings.
    [#2116]

  - Added ``remove_invalid`` and ``reset_ids`` keywords to the
    ``results_to_init_params`` and ``results_to_model_params`` methods of
    ``PSFPhotometry`` and ``IterativePSFPhotometry``. [#2131]

  - Added a ``decode_flags`` convenience method to ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` classes to decode the bitwise flags from
    the results table. [#2132, #2136]

  - Added a ``return_bit_flags`` keyword to the ``decode_psf_flags``
    function. [#2136]

  - Added ``__repr__`` methods to ``ImagePSF`` and ``GriddedPSFModel``.
    [#2134]

  - Added a ``shape`` property to ``ImagePSF``. [#2158]

  - ``EPSFBuilder`` now automatically excludes stars that repeatedly
    fail fitting and emits warnings with specific failure reasons.
    [#2158, #2165]

  - Added validation and automatic shape handling for ``fit_shape=None``
    in ``fit_2dgaussian`` and ``fit_fwhm``. The functions now require
    explicit ``fit_shape`` for multiple sources and emit an informative
    warning for single-source fitting. [#2164]

  - The ``fit_fwhm`` and ``fit_2dgaussian`` ``xypos`` value can now be
    input as a ``zip`` object. [#2164]

- ``photutils.psf_matching``

  - Added a ``regularization`` keyword to ``make_kernel`` to regularize
    division by near-zero values in the source Optical Transfer Function.
    [#2170, #2171, #2175]

  - Added ``make_wiener_kernel`` function that uses Wiener
    regularization to make a PSF matching kernel. [#2171, #2172, #2175]

  - ``make_kernel`` now validates input PSFs (2D, odd dimensions,
    centered) and the window function output. [#2170]

  - ``resize_psf`` now validates input PSFs and pixel scales. [#2170]

  - Added ``__repr__`` methods to ``CosineBellWindow``, ``HanningWindow``,
    ``SplitCosineBellWindow``, ``TopHatWindow``, and ``TukeyWindow``
    classes. [#2176]

- ``photutils.segmentation``

  - The ``SourceCatalog`` ``fluxfrac_radius`` now caches results by
    ``fluxfrac`` value. Repeated calls with the same ``fluxfrac`` return
    the cached result without recomputation. [#2197]

  - The radial step used when searching for a bracketing interval in
    ``SourceCatalog`` ``fluxfrac_radius`` is now set to 10% of the current
    ``max_radius``, bounding the fallback loop to at most ~10 iterations
    regardless of source size. [#2197]

  - Improved the performance (~6-9x speedup) of ``SourceCatalog``
    ``min_value``, ``max_value``, ``segment_flux``, ``segment_flux_err``,
    ``background_sum``, and ``background_mean``. [#2199]

  - Added ``SegmentationImage`` ``get_segment`` and ``get_segments``
    methods to return the ``Segment`` object(s) for a given label or list
    of labels. [#2228, #2256]

  - Added the ability to input ``RegionVisual`` keywords to the
    ``SegmentationImage`` ``to_regions`` method. [#2228]

  - Added ``SegmentationImage`` ``get_polygon``, ``get_polygons``,
    ``get_patch``, ``get_patches``, ``get_region``, and ``get_regions``
    methods to return the polygon, patch, or region for a given segment
    label or list of labels. [#2232]

  - Improved the performance of the ``SegmentationImage``
    ``keep_labels`` method and ``missing_labels`` attribute. [#2234]

  - Improved the performance of ``SourceCatalog``
    ``centroid_win`` (~3.5x speedup), ``centroid_quad``,
    ``fluxfrac_radius`` (~6x speedup), ``kron_radius`` (~2x speedup),
    ``moments``, ``moments_central``, ``perimeter``, and Kron
    photometry. [#2238]

- ``photutils.utils``

  - Significantly improved the performance (by factors of 3 or more) of
    ``ShepardIDWInterpolator`` [#2187].

  - Added a ``use_future_column_names`` context manager for temporarily
    enabling future column names in a scoped, thread-safe,
    and async-safe way without modifying the global
    ``photutils.future_column_names`` flag. [#2258]

Bug Fixes
^^^^^^^^^

- ``photutils.background``

  - Fixed ``Background2D`` raising ``AttributeError`` when passed a
    function as ``bkg_estimator`` or ``bkgrms_estimator`` instead of a
    class instance with a ``sigma_clip`` attribute. [#2181]

  - Fixed silent truncation of background estimates when integer input
    data were provided to ``Background2D``. Integer inputs now produce
    ``np.float32`` output to preserve precision from interpolation.
    [#2181]

- ``photutils.centroids``

  - Fixed a bug in ``centroid_sources`` where the input error array
    could be ignored if more than one source was input. [#2179]

- ``photutils.datasets``

  - Fixed a bug in ``apply_poisson_noise`` where the returned image
    could have a different dtype than the input. [#2173]

- ``photutils.detection``

  - Fixed ``StarFinder`` mutating the input ``kernel`` array during
    normalization. [#2201]

  - Fixed an edge case of ``find_peaks`` not excluding NaN pixel
    locations from peak detection, which could produce false peaks when
    the NaN fill value was a local maximum. [#2247]

- ``photutils.isophote``

  - ``build_ellipse_model`` now integrates over all angles instead of
    stopping once it hits the edge of the output image. [#2156]

- ``photutils.morphology``

  - Fixed issues with negative pixel values input to ``gini``. [#2178]

- ``photutils.profiles``

  - Fixed an issue where the mask (input and nonfinite values) was
    not applied to the raw data profile. [#2184]

- ``photutils.psf``

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now handle
    nonfinite (NaN or inf) local background values instead of raising
    an error. Three new flags have been added to identify sources with
    nonfinite values: flag 512 for nonfinite fitted positions, flag
    1024 for nonfinite fitted flux, and flag 2048 for nonfinite local
    background. [#2131]

  - Fixed a bug in ``EPSFBuilder`` where the ``recentering_boxsize`` was
    being applied in oversampled space instead of the original star pixel
    space. [#2168]

- ``photutils.segmentation``

  - Fixed a bug in ``SourceCatalog`` where the (x, y) coordinates were
    swapped in the ``map_coordinates`` call used to interpolate the
    background at source centroids, causing ``background_centroid`` to
    return incorrect values. [#2198]

  - Fixed an issue in ``SourceCatalog`` where incorrect masking behavior
    could occur when ``apermask_method='none'``. [#2198]

  - Fixed an issue in ``SourceCatalog`` where unrealistically large
    ``kron_radius`` values could cause out-of-memory issues. [#2237]

API Changes
^^^^^^^^^^^

- ``photutils``

  - Passing optional arguments positionally to all functions, classes,
    and methods in ``photutils`` is now deprecated. In the future, all
    optional arguments must be passed as keyword arguments. [#2219]

- ``photutils.aperture``

  - The ``ApertureStats`` ``covar_sigx2``, ``covar_sigxy``, and
    ``covar_sigy2`` attributes have been renamed to ``covariance_xx``,
    ``covariance_xy``, and ``covariance_yy``, respectively. The old
    names are deprecated. [#2241]

  - The ``ApertureStats`` ``cxx``, ``cxy``, and ``cyy`` attributes have
    been renamed to ``ellipse_cxx``, ``ellipse_cxy``, and
    ``ellipse_cyy``, respectively. The old names are deprecated. [#2241]

  - The ``ApertureStats`` ``data_sumcutout`` and ``error_sumcutout``
    attributes have been renamed to ``data_sum_cutout`` and
    ``error_sum_cutout``, respectively. The old names are deprecated.
    [#2241]

  - The ``ApertureStats`` ``get_id`` and ``get_ids`` methods have been
    renamed to ``select_id`` and ``select_ids``, respectively. The old
    names are deprecated. [#2241]

  - The ``ApertureStats`` ``semimajor_sigma`` and ``semiminor_sigma``
    attributes/columns have been renamed to ``semimajor_axis`` and
    ``semiminor_axis``, respectively. The old names are deprecated.
    [#2241]

  - The ``ApertureStats`` ``xcentroid`` and ``ycentroid``
    attributes/columns have been renamed to ``x_centroid`` and
    ``y_centroid``, respectively. The old names are deprecated.
    [#2241]

  - The ``xcenter`` and ``ycenter`` column names in the table returned
    by ``aperture_photometry`` have been renamed to ``x_center`` and
    ``y_center``, respectively. The old names are deprecated. [#2241]

  - The ``CircularMaskMixin``, ``EllipticalMaskMixin``, and
    ``RectangularMaskMixin`` classes are now deprecated. The mask
    generation is now handled internally by the ``PixelAperture``
    base class. [#2242]

- ``photutils.background``

  - Removed the deprecated ``edge_method`` keyword from ``Background2D``.
    [#2102]

  - Removed the deprecated ``background_mesh_masked``,
    ``background_rms_mesh_masked``, and ``mesh_nmasked`` properties from
    ``Background2D``. [#2102]

  - Removed the deprecated ``grid_mode`` keyword from
    ``BkgZoomInterpolator``. [#2102]

  - The ``interpolator`` keyword argument for ``Background2D`` is
    now deprecated. When ``interpolator`` is eventually removed,
    the ``scipy.ndimage.zoom`` cubic spline interpolator will always be
    used to resize the low-resolution arrays. The behavior will be
    identical to the current default. [#2108]

  - The ``Background2D`` ``npixels_mesh`` and ``npixels_map`` properties
    have been renamed to ``n_pixels_mesh`` and ``n_pixels_map``,
    respectively. The old names are deprecated. [#2241]

  - The ``BkgIDWInterpolator`` and ``BkgZoomInterpolator`` classes are
    now deprecated. [#2108]

  - The ``Background2D`` ``bkgrms_estimator`` keyword argument has been
    renamed to ``bkg_rms_estimator``. The old name is deprecated.
    [#2241]

- ``photutils.centroids``

  - The ``xpeak``, ``ypeak``, and ``search_boxsize`` keyword arguments
    for ``centroid_quadratic`` are now deprecated. Use
    ``centroid_sources`` to centroid sources at specific positions.
    [#2160]

- ``photutils.datasets``

  - The ``get_path``, ``load_spitzer_image``, ``load_spitzer_catalog``,
    and ``load_star_image`` functions are now deprecated and will be
    removed in a future version. [#2135]

- ``photutils.detection``

  - ``find_peaks`` now returns a ``QTable`` instead of a ``Table``.
    [#2201]

  - The ``sharplo`` and ``sharphi`` keyword arguments for
    ``DAOStarFinder`` and ``IRAFStarFinder`` are now deprecated. Use
    the ``sharpness_range=(lower, upper)`` tuple keyword instead. Set
    ``sharpness_range=None`` to disable sharpness filtering. [#2216]

  - The ``roundlo`` and ``roundhi`` keyword arguments for
    ``DAOStarFinder`` and ``IRAFStarFinder`` are now deprecated. Use
    the ``roundness_range=(lower, upper)`` tuple keyword instead. Set
    ``roundness_range=None`` to disable roundness filtering. [#2216]

  - The ``minsep_fwhm`` keyword argument for ``IRAFStarFinder`` is
    now deprecated. Use ``min_separation`` instead. [#2216]

  - The ``peakmax`` keyword argument for ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder`` is now deprecated. Use
    ``peak_max`` instead. [#2216]

  - The ``brightest`` keyword argument for ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder`` is now deprecated. Use
    ``n_brightest`` instead. [#2216]

  - The ``npeaks`` keyword argument for ``find_peaks`` is now
    deprecated. Use ``n_peaks`` instead. [#2241]

  - The default ``min_separation`` for ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder`` is now ``None``, which
    computes a default separation of ``2.5 * fwhm`` (or ``2.5 *
    (min(kernel.shape) // 2)`` for ``StarFinder``) consistent across all
    three star finders. [#2216]

  - The ``xcentroid`` and ``ycentroid`` column/attribute names for
    ``DAOStarFinder``, ``IRAFStarFinder``, and ``StarFinder`` catalog
    classes are deprecated. Use ``x_centroid`` and ``y_centroid``
    instead. The ``cutout_xcentroid`` and ``cutout_ycentroid`` attributes
    are also deprecated in favor of ``cutout_x_centroid`` and
    ``cutout_y_centroid``. [#2241]

  - The ``IRAFStarFinder`` and ``StarFinder`` ``pa`` attribute/column
    has been renamed to ``orientation``. The old name is deprecated.
    [#2241]

  - The ``npix`` column/attribute in ``DAOStarFinder`` and
    ``IRAFStarFinder`` catalogs has been renamed to ``n_pixels``. The
    old name is deprecated. [#2241]

  - The ``IRAFStarFinder`` and ``StarFinder`` ``orientation`` (was
    ``pa``) values are now always returned as a ``Quantity`` array in the
    range [0, 360) degrees. [#2224, #2225]

- ``photutils.isophote``

  - The ``Isophote`` and ``IsophoteList`` ``grad_error`` and
    ``grad_r_error`` attributes have been renamed to ``gradient_err`` and
    ``gradient_rel_err``, respectively. The old names are deprecated.
    [#2241]

  - The ``EllipseSample`` ``gradient_error`` and
    ``gradient_relative_error`` attributes have been renamed to
    ``gradient_err`` and ``gradient_rel_err``, respectively. The old names
    are deprecated. [#2241]

  - The ``grad_error`` and ``grad_rerror`` column names in the
    isophote output table have been renamed to ``gradient_err`` and
    ``gradient_rel_err``, respectively. The old names are deprecated.
    [#2241]

  - The ``nclip`` parameter in ``Ellipse.fit_image``,
    ``Ellipse.fit_isophote``, and ``EllipseSample`` has been renamed to
    ``n_clip``. The old name is deprecated. [#2241]

  - The ``Isophote`` and ``IsophoteList`` ``niter``, ``ndata``, and
    ``nflag`` attributes have been renamed to ``n_iter``, ``n_data``, and
    ``n_flag``, respectively. The old names are deprecated. [#2241]

- ``photutils.profiles``

  - Cached Gaussian fits to the radial profile are now automatically
    invalidated when the profile normalization changes, so the fit is
    always consistent with the current profile. [#2185]

- ``photutils.psf``

  - The ``photutils.psf.matching`` subpackage has been moved to
    ``photutils.psf_matching``. Importing from the old location is
    deprecated. [#2167]

  - Removed the deprecated ``IntegratedGaussianPRF`` and ``PRFAdapter``
    classes. [#2103]

  - The ``grid_from_epsfs`` helper function is now deprecated. Instead,
    use ``GriddedPSFModel`` directly. [#2111]

  - The ``EPSFFitter`` class is now deprecated. Use the ``fitter``,
    ``fit_shape``, and ``fitter_maxiters`` parameters of ``EPSFBuilder``
    instead. [#2159]

  - Removed the ``ModelImageMixin`` class. [#2133]

  - Removed the ``ModelGridPlotMixin`` class. [#2137]

  - Removed the ``norm_radius`` keyword from ``EPSFBuilder``. [#2158]

  - Removed the deprecated ``FittableImageModel`` and ``EPSFModel``
    classes. Use ``ImagePSF`` instead. [#2158]

  - ``EPSFBuilder`` now returns an ``EPSFBuildResult`` dataclass
    containing the ePSF, fitted stars, iteration count, convergence
    status, and excluded star diagnostics. Tuple unpacking is still
    supported for backward compatibility. [#2158]

  - ``LinkedEPSFStar`` no longer inherits from ``EPSFStars``. [#2158]

  - The ``npixfit`` column in ``PSFPhotometry`` results has been renamed
    to ``n_pixels_fit``. The old name is deprecated. [#2241]

  - The ``NPIXFIT_PARTIAL`` (``npixfit_partial``) PSF flag has been
    renamed to ``N_PIXELS_FIT_PARTIAL`` (``n_pixels_fit_partial``). The
    old name is deprecated. [#2241]

  - The ``PSFPhotometry`` and ``IterativePSFPhotometry``
    ``localbkg_estimator`` keyword argument has been renamed to
    ``local_bkg_estimator``. The old name is deprecated. [#2241]

  - The ``PSFPhotometry`` and ``IterativePSFPhotometry``
    ``include_localbkg`` keyword argument in ``make_model_image``
    and ``make_residual_image`` has been renamed to
    ``include_local_bkg``. The old name is deprecated. [#2241]

- ``photutils.psf_matching``

  - Renamed ``create_matching_kernel`` to ``make_kernel``. The old name
    is deprecated. [#2171]

  - ``make_kernel`` now raises ``ValueError`` if PSFs are not
    2D, have even dimensions, or do not have the same shape. [#2170]

  - ``resize_psf`` now raises ``ValueError`` if the PSF is not 2D, has
    even dimensions, or if pixel scales are not positive. [#2170]

  - ``make_kernel`` now raises ``TypeError`` if the
    ``window`` parameter is not callable. [#2170]

- ``photutils.segmentation``

  - The ``SourceCatalog`` ``orientation`` property is now always
    returned in the range [0, 360) degrees. [#2224]

  - The ``SegmentationImage`` ``nlabels``, ``data_ma``,
    ``deblended_labels_map``, and ``deblended_labels_inverse_map``
    attributes have been renamed to ``n_labels``, ``data_masked``,
    ``deblended_label_to_parent``, and ``parent_to_deblended_labels``,
    respectively. The old names are deprecated. [#2241]

  - The ``Segment`` ``data_ma`` attribute has been renamed to
    ``data_masked``. The old name is deprecated. [#2241]

  - The ``SourceCatalog`` ``data``, ``error``, ``background``, and
    ``segment`` attributes have been renamed to ``data_cutout``,
    ``error_cutout``, ``background_cutout``, and ``segment_cutout``,
    respectively. The old names are deprecated. [#2241]

  - The ``SourceCatalog`` ``data_ma``, ``error_ma``, ``background_ma``,
    and ``segment_ma`` attributes have been renamed to
    ``data_cutout_masked``, ``error_cutout_masked``,
    ``background_cutout_masked``, and ``segment_cutout_masked``,
    respectively. The old names are deprecated. [#2241]

  - The ``SourceCatalog`` ``convdata`` and ``convdata_ma`` attributes
    have been renamed to ``conv_data_cutout`` and
    ``conv_data_cutout_masked``, respectively. The old names are
    deprecated. [#2241]

  - The ``SourceCatalog`` ``cutout_minval_index`` and
    ``cutout_maxval_index`` attributes have been renamed to
    ``cutout_min_value_index`` and ``cutout_max_value_index``,
    respectively. The old names are deprecated. [#2241]

  - The ``SourceCatalog`` ``minval_index``, ``maxval_index``,
    ``minval_xindex``, ``minval_yindex``, ``maxval_xindex``, and
    ``maxval_yindex`` attributes have been renamed to
    ``min_value_index``, ``max_value_index``, ``min_value_xindex``,
    ``min_value_yindex``, ``max_value_xindex``, and
    ``max_value_yindex``, respectively. The old names are deprecated.
    [#2241]

  - The ``SourceCatalog`` ``covar_sigx2``, ``covar_sigxy``, and
    ``covar_sigy2`` attributes/columns have been renamed to
    ``covariance_xx``, ``covariance_xy``, and ``covariance_yy``,
    respectively. The old names are deprecated. [#2241]

  - The ``SourceCatalog`` ``cxx``, ``cxy``, and ``cyy``
    attributes/columns have been renamed to ``ellipse_cxx``,
    ``ellipse_cxy``, and ``ellipse_cyy``, respectively. The old names
    are deprecated. [#2241]

  - The ``SourceCatalog`` ``segment_fluxerr`` and ``kron_fluxerr``
    attributes/columns have been renamed to ``segment_flux_err`` and
    ``kron_flux_err``, respectively. The old names are deprecated.
    [#2241]

  - The ``SourceCatalog`` ``fluxfrac_radius`` attribute has been renamed
    to ``flux_radius``. The old name is deprecated. [#2241]

  - The ``SourceCatalog`` ``get_label`` and ``get_labels`` methods have
    been renamed to ``select_label`` and ``select_labels``,
    respectively. The old names are deprecated. [#2241]

  - The ``SourceCatalog`` ``add_extra_property``,
    ``remove_extra_property``, ``remove_extra_properties``, and
    ``rename_extra_property`` methods have been renamed to
    ``add_property``, ``remove_property``, ``remove_properties``, and
    ``rename_property``, respectively. The ``extra_properties``
    attribute has been renamed to ``custom_properties``. The old names
    are deprecated. [#2241]

  - The ``SourceCatalog`` ``nlabels`` and ``localbkg_width`` attributes
    have been renamed to ``n_labels`` and ``local_bkg_width``,
    respectively. The old names are deprecated. [#2241]

  - The ``SourceCatalog`` ``semimajor_sigma`` and ``semiminor_sigma``
    attributes/columns have been renamed to ``semimajor_axis`` and
    ``semiminor_axis``, respectively. The old names are deprecated.
    [#2241]

  - The ``SourceCatalog`` ``xcentroid``, ``ycentroid``,
    ``xcentroid_win``, ``ycentroid_win``, ``xcentroid_quad``, and
    ``ycentroid_quad`` attributes/columns have been renamed to
    ``x_centroid``, ``y_centroid``, ``x_centroid_win``,
    ``y_centroid_win``, ``x_centroid_quad``, and ``y_centroid_quad``,
    respectively. The old names are deprecated. [#2241]

  - The ``SourceCatalog`` ``segment_img``, ``localbkg_width``,
    ``apermask_method``, and ``detection_cat`` keyword arguments have
    been renamed to ``segmentation_image``, ``local_bkg_width``,
    ``aperture_mask_method``, and ``detection_catalog``, respectively.
    The old names are deprecated. [#2241]

  - The ``SourceFinder`` ``npixels``, ``nlevels``, and ``nproc``
    attributes have been renamed to ``n_pixels``, ``n_levels``, and
    ``n_processes``, respectively. The old names are deprecated. [#2241]

  - The ``nsigma`` parameter in ``detect_threshold`` has been renamed
    to ``n_sigma``. The old name is deprecated. [#2241]

  - The ``npixels`` parameter in ``detect_sources`` has been renamed
    to ``n_pixels``. The old name is deprecated. [#2241]

  - The ``segment_img``, ``npixels``, ``nlevels``, and ``nproc``
    parameters in ``deblend_sources`` have been renamed to
    ``segmentation_image``, ``n_pixels``, ``n_levels``, and
    ``n_processes``, respectively. The old names are deprecated. [#2241]

  - The ``npixels``, ``nlevels``, and ``nproc`` parameters in
    ``SourceFinder`` have been renamed to ``n_pixels``, ``n_levels``,
    and ``n_processes``, respectively. The old names are deprecated.
    [#2241]

  - The ``SourceCatalog`` ``to_table`` default columns no longer
    includes ``local_background``. [#2252]

- ``photutils.utils``

  - The ``ImageDepth`` ``nsigma``, ``napers``, and ``niters`` parameters
    have been renamed to ``n_sigma``, ``n_apertures``, and ``n_iters``,
    respectively. The old names are deprecated. The ``napers_used``
    attribute has also been renamed to ``n_apertures_used``. [#2241]

  - The ``make_random_cmap`` ``ncolors`` parameter has been renamed
    to ``n_colors``. The old name is deprecated. [#2241]

  - The ``ShepardIDWInterpolator`` ``reg`` parameter in ``__call__``
    has been renamed to ``regularization``. The old name is deprecated.
    [#2241]


2.3.0 (2025-09-15)
------------------

General
^^^^^^^

- The minimum required NumPy is now 1.25. [#2043]

- The minimum required SciPy is now 1.11.1. [#2043]

- The minimum required Matplotlib is now 3.8. [#2043]

- The minimum required scikit-image is now 0.21. [#2043]

New Features
^^^^^^^^^^^^

- ``photutils.isophote``

  - ``build_ellipse_model`` is now Cythonized and considerably faster.
    [#2046]

  - ``build_ellipse_model`` also has an additional optional keyword
    argument ``sma_interval``, which was previously hardcoded. [#2046]

- ``photutils.psf``

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now raise an error
    if the input ``error`` array contains nonfinite or zero values.
    [#2022]

  - ``GriddedPSFModel`` can now be used with a single input ePSF model,
    which will be equivalent to ``ImagePSF``. [#2034]

  - The ``finder`` callable input to ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` is no longer restricted to have x and y
    column names of ``'xcentroid'`` and ``'ycentroid'``. The allowed
    column names are now the same as those allowed in the
    ``init_params`` table. [#2072]

  - Added a ``group_warning_threshold`` keyword to ``PSFPhotometry`` and
    ``IterativePSFPhotometry``. [#2081]

  - The ``PSFPhotometry`` and ``IterativePSFPhotometry`` classes no
    longer fail for invalid sources, defined as those that have no
    overlap with the input data, are completely masked, or have too few
    unmasked pixels for a fit.  These classes have new flags (64, 128,
    256, respectively) for these invalid conditions. [#2084, #2085]

  - The ``PSFPhotometry`` and ``IterativePSFPhotometry`` classes have
    new ``results_to_init_params`` and ``results_to_model_params``
    methods for outputting fit results in different formats. [#2084]

  - When using Astropy 7.0+, the ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` ``fitter`` object now modifies the PSF
    model in place instead of creating a copy, improving performance and
    significantly reducing memory usage in some cases. [#2093]

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now return a
    reduced chi-squared statistic (``reduced_chi2`` column in the
    results table). [#2086]

  - The PSF photometry classes now use a dynamically generated "flat"
    model instead of a compound model for grouped sources. This
    eliminates recursion limits and significantly reduces memory usage
    for large groups. [#2100]

  - Added a ``decode_psf_flags`` utility function for decoding PSF
    photometry bit flags. [#2090]

  - Added a ``PSF_FLAGS`` object to hold all PSF photometry bit flags in
    one place. PSF_FLAGS provides readable, named constants for each bit
    flag and helper utilities for decoding bit flags. [#2091]

- ``photutils.segmentation``

  - An optional ``array`` keyword was added to the ``SourceCatalog``
    ``make_cutouts`` method. [#2023]

  - Added a ``group`` keyword to the ``SegmentationImage``
    ``to_regions`` method. [#2060, #2065]

Bug Fixes
^^^^^^^^^

- ``photutils.centroids``

  - Fixed an issue with the initial Gaussian theta units in
    ``centroid_2dg``. [#2013]

  - Fixed a corner-case issue where zero-sum arrays with ndim > 2 input
    to ``centroid_com`` would return only two np.nan coordinates instead
    of matching the dimensionality of the input array. [#2045]

- ``photutils.datasets``

  - Fixed a bug in ``make_model_image`` where the output image would not
    have units in the case where the input params had units and none
    of the models overlapped the image shape. [#2082]

  - Fixed a bug in ``make_model_image`` where an error would be raised
    if any row in the input parameters table contained nonfinite model
    parameters. Such sources are now silently ignored. [#2083]

- ``photutils.psf``

  - Fixed a bug in ``fit_2dgaussian`` and ``fit_fwhm`` where the fit
    would fail if there were NaN values in the input data. [#2030]

  - Fixed the check in ``GriddedPSFModel`` for rectangular pixel grids.
    [#2035]

  - Fixed a bug in ``PSFPhotometry`` where the ``'group_id'`` column
    would be ignored if included in the ``init_params`` table. [#2070]

  - Fixed a bug in ``PSFPhotometry`` where the output ``flux_err``
    column would not have units if the input data had units and the flux
    model parameter was fixed in value. [#2072]

  - Fixed a bug in ``PSFPhotometry`` and ``IterativePSFPhotometry``
    where an error would be raised if the x or y columns in
    ``init_params`` had units. [#2079]

  - Fixed a bug in ``PSFPhotometry`` and ``IterativePSFPhotometry`` for
    the boundary conditions where flag=2 would be set. [#2080]

  - Fixed a bug in ``EPSFBuilder`` where the output PSF would have the
    wrong shape if the input ``stars`` were nonsquare cutouts. [#2089,
    #2092]

  - Fixed a bug in the calculation of the ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` ``qfit`` and ``cfit`` to not include the
    fit weights. [#2099]

- ``photutils.segmentation``

  - Fixed an issue where a newly-defined extra property of a
    ``SourceCatalog`` with ``overwrite=True`` would not be added to
    the ``extra_properties`` attribute. [#2039]

  - Fixed an issue where the ``SegmentationImage`` ``segments``
    attribute would fail if any source segment was noncontiguous.
    [#2060]

API Changes
^^^^^^^^^^^

- ``photutils.background``

  - An explicit ``ValueError`` is now raised if the input ``data`` to
    ``Background2D`` contains all nonfinite values. [#2062]

- ``photutils.psf``

  - The ``GriddedPSFModel`` ``data`` and ``grid_xypos`` attributes are
    now read-only. [#2036]

  - The ``PSFPhotometry`` ``fit_params`` attribute is now deprecated. Use
    the ``results`` attribute instead. [#2084]

  - The deprecated ``PSFPhotometry`` ``fit_results`` attribute has been
    removed. [#2084]

- ``photutils.segmentation``

  - The ``SegmentationImage`` ``polygons`` list may now include either
    Shapely ``Polygon`` or ``MultiPolygon`` (noncontiguous) objects.
    [#2060]

  - The ``SegmentationImage`` ``to_patches`` and ``plot_patches``
    methods now return ``matplotlib.patches.PathPatch`` objects. [#2060]

  - The ``SegmentationImage`` ``to_regions`` method now returns
    ``PolygonPixelRegion`` regions that have the segment label stored in
    the object ``meta`` dictionary. [#2060]


2.2.0 (2025-02-18)
------------------

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Add an ``aperture_to_region`` function to convert an Aperture object
    to an astropy ``Region`` or ``Regions`` object. [#2009]

- ``photutils.profiles``

  - Added ``data_radius`` and ``data_profile`` attributes to the
    ``RadialProfile`` class for calculating the raw radial profile.
    [#2001]

- ``photutils.segmentation``

  - Added a ``to_regions`` method to ``SegmentationImage`` that converts
    the segment outlines to a ``regions.Regions`` object. [#2010]

Bug Fixes
^^^^^^^^^

- ``photutils.segmentation``

  - Fixed an issue where the ``SegmentationImage`` ``polygons``
    attribute would raise an error if any source segment contained a
    hole. [#2005]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - The ``theta`` attribute of ``EllipticalAperture``,
    ``EllipticalAnnulus``, ``RectangularAperture``, and
    ``RectangularAnnulus`` is now always returned as an angular
    ``Quantity``. [#2008]


2.1.0 (2025-01-06)
------------------

General
^^^^^^^

- The minimum required Python is now 3.11. [#1958]

- The minimum required gwcs is now 0.20. [#1961]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - The ``aperture_photometry`` output table will now include a
    ``sky_center`` column if ``wcs`` is input, even if the input aperture
    is not a sky aperture. [#1965]

- ``photutils.datasets``

  - A ``params_map`` keyword was added to ``make_model_image`` to allow
    a custom mapping between model parameter names and column names in
    the parameter table. [#1994]

- ``photutils.detection``

  - The ``find_peaks`` ``border_width`` keyword can now accept two
    values, indicating the border width along the y and x edges,
    respectively. [#1957]

- ``photutils.morphology``

  - An optional ``mask`` keyword was added to the ``gini`` function.
    [#1979]

- ``photutils.segmentation``

  - Added ``deblended_labels``, ``deblended_labels_map``, and
    ``deblended_labels_inverse_map`` properties to ``SegmentationImage``
    to identify and map any deblended labels. [#1988]

Bug Fixes
^^^^^^^^^

- ``photutils.segmentation``

  - Fixed a bug where the table output from the ``SourceCatalog``
    ``to_table`` method could have column names with a ``np.str_``
    representation instead of ``str`` representation when using NumPy
    2.0+. [#1956]

  - Fixed a bug to ensure that the dtype of the ``SegmentationImage``
    ``labels`` always matches the image dtype. [#1986]

  - Fixed an issue with the source labels after source deblending when
    using ``relabel=False``. [#1988]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - The ``xcenter`` and ``ycenter`` columns in the table returned by
    ``aperture_photometry`` no longer have (pixel) units for consistency
    with other tools. [#1993]

- ``photutils.detection``

  - When ``exclude_border`` is set to ``True`` in the ``DAOStarFinder``
    and ``StarFinder`` classes, the excluded border region can be
    different along the x and y edges if the kernel shape is rectangular.
    [#1957]

  - Detected sources that match interval ends for sharpness, roundness, and
    maximum peak values (``sharplo``, ``sharphi``, ``roundlo``, ``roundhi``,
    and ``peakmax``) are now included in the returned table of detected
    sources by ``DAOStarFinder`` and ``IRAFStarFinder``. [#1978]

  - Detected sources that match the maximum peak value (``peakmax``)
    are now included in the returned table of detected sources by
    ``StarFinder``. [#1990]

- ``photutils.morphology``

  - The ``gini`` function now returns zero instead of NaN if the
    (unmasked) data values sum to zero. [#1979]

- ``photutils.psf``

  - The ``'viridis'`` color map is now the default in the
    ``GriddedPSFModel`` ``plot_grid`` method when ``deltas=True``.
    [#1954]

  - The ``GriddedPSFModel`` ``plot_grid`` color bar now matches the
    height of the displayed image. [#1955]


2.0.2 (2024-10-24)
------------------

Bug Fixes
^^^^^^^^^

- Due to an upstream bug in ``bottleneck`` with ``float32`` arrays,
  ``bottleneck`` nan-functions are now used internally only for
  ``float64`` arrays. Performance may be impacted for computations
  involving arrays with dtype other than ``float64``. Affected functions
  are used in the ``aperture``, ``background``, ``detection``,
  ``profiles``, ``psf``, and ``segmentation`` subpackages. This change
  has no impact if ``bottleneck`` is not installed.

- ``photutils.background``

  - Fixed a bug in ``Background2D`` where an error would be raised
    when using the ``BkgIDWInterpolator`` interpolator when any mesh was
    excluded, e.g., due to an input mask. [#1940]

- ``photutils.detection``

  - Fixed a bug in the star finders (``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder``) when
    ``exclude_border=True``. Also, fixed an issue with
    ``exclude_border=True`` where if all sources were in the border
    region then an error would be raised. [#1943]


2.0.1 (2024-10-16)
------------------

Bug Fixes
^^^^^^^^^

- ``photutils.background``

  - Fixed a bug in ``SExtractorBackground`` where the dimensionality of
    the returned value would not be preserved if the output was a single
    value. [#1934]

  - Fixed an issue in ``Background2D`` where if the ``box_size`` equals
    the input array shape, the input data array could be modified. [#1935]


2.0.0 (2024-10-14)
------------------

General
^^^^^^^

- The ``regions`` package is now an optional dependency. [#1813]

- The minimum required Astropy is now 5.3. [#1839]

- SciPy is now a required dependency. [#1880]

- The minimum required SciPy is now 1.10. [#1880]

- The minimum required NumPy is now 1.24. [#1881]

- The minimum required Matplotlib is now 3.7. [#1881]

- The minimum required GWCS is now 0.19. [#1881]

- Importing tools from all subpackages now requires including the
  subpackage name. Also, PSF matching tools must now be imported from
  ``photutils.psf.matching`` instead of ``photutils.psf``. [#1879, #1904]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - The metadata in the tables generated by ``aperture_photometry`` and
    ``ApertureStats`` now include the aperture name and shape
    parameters. [#1849]

  - ``aperture_photometry`` and ``ApertureStats`` now accept supported
    ``regions.Region`` objects, i.e., those corresponding to circular,
    elliptical, and rectangular apertures. [#1813, #1852]

  - A new ``region_to_aperture`` convenience function has been added to
    convert supported ``regions.Region`` objects to ``Aperture`` objects.
    [#1813, #1852]

- ``photutils.background``

  - The ``Background2D`` class has been refactored to significantly
    reduce its memory usage. In some cases, it is also significantly
    faster. [#1870, #1872, #1873]

  - A new ``npixels_mesh`` property was added to ``Background2D``
    that gives a 2D array of the number of pixels used to compute the
    statistics in the low-resolution grid. [#1870]

  - A new ``npixels_map`` property was added to ``Background2D``
    that gives a 2D array of the number of pixels used to compute the
    statistics in each mesh, resized to the shape of the input data.
    [#1871]

- ``photutils.centroids``

  - ``Quantity`` arrays can now be input to ``centroid_1dg`` and
    ``centroid_2dg``. [#1861]

- ``photutils.datasets``

  - Added a new ``params_table_to_models`` function to create a list of
    models from a table of model parameters. [#1896]

- ``photutils.psf``

  - Added new ``xy_bounds`` keyword to ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` to allow one to bound the x and y
    model parameters during the fitting. [#1805]

  - The ``extract_stars`` function can now accept ``NDData`` inputs with
    uncertainty types other than ``weights``. [#1821]

  - Added new ``GaussianPSF``, ``CircularGaussianPSF``, ``GaussianPRF``,
    ``CircularGaussianPRF``, and ``MoffatPSF`` PSF model classes.
    [#1838, #1898, #1918]

  - Added new ``AiryDiskPSF`` PSF model class. [#1843, #1918]

  - Added new ``CircularGaussianSigmaPRF`` PSF model class. [#1845,
    #1918]

  - The ``IntegratedGaussianPRF`` model now supports units. [#1838]

  - A new ``results`` attribute was added to ``PSFPhotometry`` to store
    the returned table of fit results. [#1858]

  - Added new ``fit_fwhm`` convenience function to estimate the FWHM of
    one or more sources in an image by fitting a circular 2D Gaussian PSF
    model. [#1859, #1887, #1899, #1918]

  - Added new ``fit_2dgaussian`` convenience function to fit a circular
    2D Gaussian PSF to one or more sources in an image. [#1859, #1887,
    #1899]

  - Added new ``ImagePSF`` model class to represent a PSF model as an
    image. [#1890]

  - The ``GriddedPSFModel`` model now has a ``bounding_box`` method to
    return the bounding box of the model. [#1891]

  - The ``GriddedPSFModel`` class has been refactored to significantly
    improve its performance. In typical PSF photometry use cases, it is
    now about 4 times faster than previous versions. [#1903]

- ``photutils.segmentation``

  - Reduced the memory usage and improved the performance of source
    deblending with ``deblend_sources`` and ``SourceFinder``. [#1924,
    #1925, #1926]

  - Improved the accuracy of the progress bar in ``deblend_sources`` and
    ``SourceFinder`` when using multiprocessing. Also added the source
    ID label number to the progress bar. [#1925, #1926]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed a bug checking that the ``subpixels`` keyword is a strictly
    positive integer. [#1816]

- ``photutils.datasets``

  - Fixed an issue in ``make_model_image`` where if the ``bbox_factor``
    was input and the model bounding box did not have a ``factor`` keyword
    then an error would be raised. [#1921]

- ``photutils.detection``

  - Fixed an issue where ``DAOStarFinder`` would not return any sources
    if the input ``threshold`` was set to zero due to the ``flux`` being
    nonfinite. [#1882]

- ``photutils.isophote``

  - Fixed a bug in ``build_ellipse_model`` where if
    ``high_harmonics=True``, the harmonics were not correctly added to
    the model. [#1810]

- ``photutils.psf``

  - Fixed a bug in ``make_psf_model`` where if the input model had
    amplitude units, an error would be raised. [#1894]

API Changes
^^^^^^^^^^^

- The ``sklearn`` version information has been removed from the meta
  attribute in output tables. ``sklearn`` was removed as an optional
  dependency in 1.13.0. [#1807]

- ``photutils.background``

  - The ``Background2D`` ``background_mesh`` and ``background_rms_mesh``
    properties will have units if the input data has units. [#1870]

  - The ``Background2D`` ``edge_method`` keyword is now deprecated.
    When ``edge_method`` is eventually removed, the ``'pad'`` option
    will always be used. [#1870]

  - The ``Background2D`` ``background_mesh_masked``,
    ``background_rms_mesh_masked``, and ``mesh_nmasked`` properties are
    now deprecated. [#1870]

  - To reduce memory usage, ``Background2D`` no longer keeps a cached
    copy of the returned ``background`` and ``background_rms`` properties.
    [#1870]

  - The ``Background2D`` ``data``, ``mask``, ``total_mask``, ``nboxes``,
    ``box_npixels``, and ``nboxes_tot`` attributes have been removed.
    [#1870]

  - The ``BkgZoomInterpolator`` ``grid_mode`` keyword is now deprecated.
    When ``grid_mode`` is eventually removed, the `True` option will
    always be used. [#1870]

  - The ``Background2D`` ``background``, ``background_rms``,
    ``background_mesh``, and ``background_rms_mesh`` properties now have
    the same ``dtype`` as the input data. [#1922]

- ``photutils.centroids``

  - For consistency with other fitting functions (including PSF
    fitting), the ``centroid_1dg`` and ``centroid_2dg`` functions
    now fit only a 1D or 2D Gaussian model, respectively, excluding
    any constant component. The input data are required to be
    background-subtracted. [#1861]

  - The fitter used in ``centroid_1dg`` and ``centroid_2dg`` was changed
    from ``LevMarLSQFitter`` to ``TRFLSQFitter``. ``LevMarLSQFitter`` uses
    the legacy SciPy function ``scipy.optimize.leastsq``, which is no
    longer recommended. [#1917]

- ``photutils.datasets``

  - The deprecated ``make`` module has been removed. Instead of
    importing functions from ``photutils.datasets.make``, import
    functions from ``photutils.datasets``. [#1884]

  - The deprecated ``make_model_sources_image``,
    ``make_gaussian_prf_sources_image``, ``make_gaussian_sources_table``,
    ``make_test_psf_data``, ``make_random_gaussians_table``, and
    ``make_imagehdu`` functions have been removed. [#1884]

- ``photutils.detection``

  - The deprecated ``sky`` keyword in ``DAOStarFinder`` and
    ``IRAFStarFinder`` has been removed. Also, there will no longer be a
    ``sky`` column in the output table. [#1884]

  - The ``DAOStarFinder`` ``flux`` and ``mag`` columns were changed
    to give sensible values. Previously, the ``flux`` value was defined
    by the original DAOFIND algorithm as a measure of the intensity
    ratio of the amplitude of the best fitting Gaussian function at the
    object position to the detection threshold. A ``daofind_mag`` column
    was added for comparison to the original IRAF DAOFIND algorithm.
    [#1885]

- ``photutils.isophote``

  - The ``build_ellipse_model`` function now raises a ``ValueError`` if
    the input ``isolist`` is empty. [#1809]

- ``photutils.profiles``

  - The fitter used in ``RadialProfile`` to fit the profile
    with a Gaussian was changed from ``LevMarLSQFitter`` to
    ``TRFLSQFitter``. ``LevMarLSQFitter`` uses the legacy SciPy function
    ``scipy.optimize.leastsq``, which is no longer recommended. [#1899]

- ``photutils.psf``

  - The ``IntegratedGaussianPRF`` class now must be initialized using
    keyword-only arguments. [#1838]

  - The ``IntegratedGaussianPRF`` class has been moved to the new
    ``functional_models`` module. [#1838]

  - The ``models`` and ``griddedpsfmodel`` modules have been renamed to
    ``image_models`` and ``gridded_models``, respectively. [#1838]

  - The ``IntegratedGaussianPRF`` model class has been renamed to
    ``CircularGaussianSigmaPRF``. ``IntegratedGaussianPRF`` is now
    deprecated. [#1845]

  - Some PSF tools have moved to new modules. The ``PRFAdapter``
    class and the ``make_psf_model`` and ``grid_from_epsfs``
    functions have been moved to the new ``model_helpers`` module.
    The ``make_psf_model_image`` function has been moved to the new
    ``simulations`` module. It is recommended that all of these tools be
    imported from ``photutils.psf`` without using the submodule name.
    [#1854, #1901]

  - The ``PSFPhotometry`` ``fit_results`` attribute has been renamed to
    ``fit_info``. ``fit_results`` is now deprecated. [#1858]

  - The ``PRFAdapter`` class has been deprecated. Instead, use a
    ``ImagePSF`` model derived from the ``discretize_model`` function in
    ``astropy.convolution``. [#1865]

  - The ``FittableImageModel`` and ``EPSFModel`` classes have been
    deprecated. Instead, use the new ``ImagePSF`` model class. [#1890]

  - The default fitter for ``PSFPhotometry``,
    ``IterativePSFPhotometry``, and ``EPSFFitter`` was changed from
    ``LevMarLSQFitter`` to ``TRFLSQFitter``. ``LevMarLSQFitter`` uses
    the legacy SciPy function ``scipy.optimize.leastsq``, which is no
    longer recommended. [#1899]

  - ``psf_shape`` is now an optional keyword in the ``make_model_image``
    and ``make_residual_image`` methods of ``PSFPhotometry`` and
    ``IterativePSFPhotometry``. The value defaults to using the model
    bounding box to define the shape and is required only if the PSF
    model does not have a bounding box attribute. [#1921]

- ``photutils.psf.matching``

  - PSF matching tools must now be imported from
    ``photutils.psf.matching`` instead of ``photutils.psf``. [#1904]

- ``photutils.segmentation``

  - The ``SegmentationImage`` ``relabel_consecutive``,
    ``reassign_label(s)``, ``keep_label(s)``, ``remove_label(s)``,
    ``remove_border_labels``, and ``remove_masked_labels`` methods now
    keep the original dtype of the segmentation image instead of always
    changing it to ``int`` (``int64``). [#1878, #1923]

  - The ``detect_sources`` and ``deblend_sources`` functions now return
    a ``SegmentationImage`` instance whose data dtype is ``np.int32``
    instead of ``int`` (``int64``) unless more than (2**31 - 1) labels
    are needed. [#1878]


1.13.0 (2024-06-28)
-------------------

General
^^^^^^^

- ``scikit-learn`` has been removed as an optional dependency. [#1774]

New Features
^^^^^^^^^^^^

- ``photutils.datasets``

  - Added a ``make_model_image`` function for generating simulated images
    with model sources. This function has more options
    and is significantly faster than the now-deprecated
    ``make_model_sources_image`` function. [#1759, #1790]

  - Added a ``make_model_params`` function to make a table of randomly
    generated model positions, fluxes, or other parameters for simulated
    sources. [#1766, #1796]

- ``photutils.detection``

  - The ``find_peaks`` function now supports input arrays with units.
    [#1743]

  - The ``Table`` returned from ``find_peaks`` now has an ``id`` column
    that contains unique integer IDs for each peak. [#1743]

  - The ``DAOStarFinder``, ``IRAFStarFinder``, and ``StarFinder``
    classes now support input arrays with units. [#1746]

- ``photutils.profiles``

  - Added an ``unnormalize`` method to ``RadialProfile`` and
    ``CurveOfGrowth`` to return the profile to the state before any
    ``normalize`` calls were run. [#1732]

  - Added ``calc_ee_from_radius`` and ``calc_radius_from_ee`` methods to
    ``CurveOfGrowth``. [#1733]

- ``photutils.psf``

  - Added an ``include_localbkg`` keyword to the ``IterativePSFPhotometry``
    ``make_model_image`` and ``make_residual_image`` methods. [#1756]

  - Added "x_fit", "xfit", "y_fit", "yfit", "flux_fit", and "fluxfit" as
    allowed column names in the ``init_params`` table input to the PSF
    photometry objects. [#1765]

  - Added a ``make_psf_model_image`` function to generate a simulated
    image from PSF models. [#1785, #1796]

  - ``PSFPhotometry`` now has a new ``fit_params`` attribute containing
    a table of the fit model parameters and errors. [#1789]

  - The ``PSFPhotometry`` and ``IterativePSFPhotometry`` ``init_params``
    table now allows the user to input columns for model parameters
    other than x, y, and flux. The column names must match the parameter
    names in the PSF model. They can also be suffixed with either the
    "_init" or "_fit" suffix. [#1793]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed an issue in ``ApertureStats`` where in very rare cases the
    ``covariance`` calculation could take a long time. [#1788]

- ``photutils.background``

  - No longer warn about NaNs in the data if those NaNs are masked in
    ``coverage_mask`` passed to ``Background2D``. [#1729]

- ``photutils.psf``

  - Fixed an issue where ``IterativePSFPhotometry`` would fail if the
    input data was a ``Quantity`` array. [#1746]

  - Fixed the ``IntegratedGaussianPRF`` class ``bounding_box`` limits to
    always be symmetric. [#1754]

  - Fixed an issue where ``IterativePSFPhotometry`` could sometimes
    issue a warning when merging tables if ``mode='all'``. [#1761]

  - Fixed a bug where the first matching column in the ``init_params``
    table was not used in ``PSFPhotometry`` and
    ``IterativePSFPhotometry``. [#1765]

  - Fixed an issue where ``IterativePSFPhotometry`` could sometimes
    raise an error about nonoverlapping data. [#1778]

  - Fixed an issue with unit handling in ``PSFPhotometry`` and
    ``IterativePSFPhotometry``. [#1792]

  - Fixed an issue in ``IterativePSFPhotometry`` where the
    ``fit_results`` attribute was not cleared between repeated calls.
    [#1793]

- ``photutils.segmentation``

  - Fixed an issue in ``SourceCatalog`` where in very rare cases the
    ``covariance`` calculation could take a long time. [#1788]

API Changes
^^^^^^^^^^^

- The ``photutils.test`` function has been removed. Instead use the
  ``pytest --pyargs photutils`` command. [#1725]

- ``photutils.datasets``

  - The ``photutils.datasets`` subpackage has been reorganized and
    the ``make`` module has been deprecated. Instead of importing
    functions from ``photutils.datasets.make``, import functions from
    ``photutils.datasets``. [#1726]

  - The ``make_model_sources_image`` function has been deprecated in
    favor of the new ``make_model_image`` function. The new function
    has more options and is significantly faster. [#1759]

  - The randomly-generated optional noise in the simulated example images
    ``make_4gaussians_image`` and ``make_100gaussians_image`` is now
    slightly different. The noise sigma is the same, but the pixel
    values differ. [#1760]

  - The ``make_gaussian_prf_sources_image`` function is now
    deprecated. Use the ``make_psf_model_image`` function or the new
    ``make_model_image`` function instead. [#1762]

  - The ``make_random_gaussians_table`` function now includes an "id"
    column and always returns both ``'flux'`` and ``'amplitude'`` columns.
    [#1763]

  - The ``make_random_models_table`` function now includes an "id"
    column. [#1764]

  - The ``make_random_gaussians_table`` function is now deprecated.
    Use the ``make_random_models_table`` function instead. [#1764]

  - The ``make_test_psf_data`` function is now deprecated. Use the new
    ``make_psf_model_image`` function instead. [#1785]

- ``photutils.detection``

  - The ``sky`` keyword in ``DAOStarFinder`` and ``IRAFStarFinder`` is
    now deprecated and will be removed in a future version. [#1747]

  - Sources that have nonfinite properties (e.g., centroid, roundness,
    sharpness, etc.) are automatically excluded from the output table in
    ``DAOStarFinder``, ``IRAFStarFinder``, and ``StarFinder``. [#1750]

- ``photutils.psf``

  - ``PSFPhotometry`` and ``IterativePSFPhotometry`` now raise a
    ``ValueError`` if the input ``psf_model`` is not two-dimensional
    with ``n_inputs=2`` and ``n_outputs=1``. [#1741]

  - The ``IntegratedGaussianPRF`` class ``bounding_box`` is now a method
    instead of an attribute for consistency with Astropy models. The
    method has a ``factor`` keyword to scale the bounding box. The
    default scale factor is 5.5 times ``sigma``. [#1754]

  - The ``IterativePSFPhotometry`` ``make_model_image`` and
    ``make_residual_image`` methods no longer include the local
    background by default. This is a backwards-incompatible change. If
    the previous behavior is desired, set ``include_localbkg=True``.
    [#1756]

  - ``IterativePSFPhotometry`` will now only issue warnings after
    all iterations are completed. [#1767]

  - The ``IterativePSFPhotometry`` ``psfphot`` attribute has been
    removed. Instead, use the ``fit_results`` attribute, which contains
    a list of ``PSFPhotometry`` instances for each fit iteration.
    [#1771]

  - The ``group_size`` column has been moved to come immediately after
    the ``group_id`` column in the output table from ``PSFPhotometry``
    and ``IterativePSFPhotometry``. [#1772]

  - The ``PSFPhotometry`` ``init_params`` table was moved from the
    ``fit_results`` dictionary to an attribute. [#1773]

  - Removed  ``local_bkg``, ``psfcenter_indices``, ``fit_residuals``,
    ``npixfit``, and ``nmodels`` keys from the ``PSFPhotometry``
    ``fit_results`` dictionary. [#1773]

  - Removed the deprecated ``BasicPSFPhotometry``,
    ``IterativelySubtractedPSFPhotometry``, ``DAOPhotPSFPhotometry``,
    ``DAOGroup``, ``DBSCANGroup``, ``GroupStarsBase``, and
    ``NonNormalizable`` classes and the ``prepare_psf_model``,
    ``get_grouped_psf_model``, and ``subtract_psf`` functions. [#1774]

  - A ``ValueError`` is now raised if the shape of the ``error`` array
    does not match the ``data`` array when calling the PSF-fitting
    classes. [#1777]

  - The ``fit_param_errs`` key was removed from the ``PSFPhotometry``
    ``fit_results`` dictionary. The fit parameter errors are now stored
    in the ``fit_params`` table. [#1789]

  - The ``cfit`` column in the ``PSFPhotometry`` and
    ``IterativePSFPhotometry`` result table will now be NaN for sources
    whose initial central pixel is masked. [#1789]


1.12.0 (2024-04-12)
-------------------

General
^^^^^^^

- The minimum required Python is now 3.10. [#1719]

- The minimum required NumPy is now 1.23. [#1719]

- The minimum required SciPy is now 1.8. [#1719]

- The minimum required scikit-image is now 0.20. [#1719]

- The minimum required scikit-learn is now 1.1. [#1719]

- The minimum required pytest-astropy is now 0.11. [#1719]

- The minimum required sphinx-astropy is now 1.9. [#1719]

- NumPy 2.0 is supported.

Bug Fixes
^^^^^^^^^

- ``photutils.background``

  - No longer warn about NaNs in the data if those NaNs are masked in
    ``mask`` passed to ``Background2D``. [#1712]

API Changes
^^^^^^^^^^^

- ``photutils.utils``

  - The default value for the ``ImageDepth`` ``mask_pad`` keyword is now
    set to 0. [#1714]


1.11.0 (2024-02-16)
-------------------

New Features
^^^^^^^^^^^^

- ``photutils.psf``

  - An ``init_params`` table is now included in the ``PSFPhotometry``
    ``fit_results`` dictionary. [#1681]

  - Added an ``include_localbkg`` keyword to the ``PSFPhotometry``
    ``make_model_image`` and ``make_residual_image`` methods. [#1691]

  - Significantly reduced the memory usage of PSF photometry when using
    a ``GriddedPSFModel`` PSF model. [#1679]

  - Added a ``mode`` keyword to ``IterativePSFPhotometry`` for
    controlling the fitting mode. [#1708]

- ``photutils.datasets``

  - Improved the performance of ``make_test_psf_data`` when generating
    random coordinates with a minimum separation. [#1668]

- ``photutils.segmentation``

  - The ``SourceFinder`` ``npixels`` keyword can now be a tuple
    corresponding to the values used for the source finder and source
    deblender, respectively. [#1688]

- ``photutils.utils``

  - Improved the performance of ``ImageDepth`` when generating
    random coordinates with a minimum separation. [#1668]

Bug Fixes
^^^^^^^^^

- ``photutils.psf``

  - Fixed an issue where PSF models produced by ``make_psf_model`` would
    raise an error with ``PSFPhotometry`` if the fit did not converge.
    [#1672]

  - Fixed an issue where ``GriddedPSFModel`` fixed model parameters were
    not respected when copying the model or fitting with the PSF
    photometry classes. [#1679]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - ``PixelAperture`` instances now raise an informative error message
    when ``positions`` is input as a ``zip`` object containing Astropy
    ``Quantity`` objects. [#1682]

- ``photutils.psf``

  - The ``GridddedPSFModel`` string representations now include the
    model ``flux``, ``x_0``, and ``y_0`` parameters. [#1680]

  - The ``PSFPhotometry`` ``make_model_image`` and ``make_residual_image``
    methods no longer include the local background by default. This is a
    backwards-incompatible change. If the previous behavior is desired,
    set ``include_localbkg=True``. [#1703]

  - The PSF photometry ``finder_results`` attribute is now returned as a
    ``QTable`` instead of a list of ``QTable``. [#1704]

  - Deprecated the ``NonNormalizable`` custom warning class in favor of
    ``AstropyUserWarning``. [#1710]

- ``photutils.segmentation``

  - The ``SourceCatalog`` ``get_label`` and ``get_labels`` methods now
    raise a ``ValueError`` if any of the input labels are invalid. [#1694]


1.10.0 (2023-11-21)
-------------------

General
^^^^^^^

- The minimum required Astropy is now 5.1. [#1627]

New Features
^^^^^^^^^^^^

- ``photutils.datasets``

  - Added a ``border_size`` keyword to ``make_test_psf_data``. [#1665]

  - Improved the generation of random PSF positions in
    ``make_test_psf_data``. [#1665]

- ``photutils.detection``

  - Added a ``min_separation`` keyword to ``DAOStarFinder`` and
    ``IRAFStarFinder``. [#1663]

- ``photutils.morphology``

  - Added a ``wcs`` keyword to ``data_properties``. [#1648]

- ``photutils.psf``

  - The ``GriddedPSFModel`` ``plot_grid`` method now returns a
    ``matplotlib.figure.Figure`` object. [#1653]

  - Added the ability for the ``GriddedPSFModel`` ``read`` method to
    read FITS files generated by WebbPSF. [#1654]

  - Added "flux_0" and "flux0" as allowed flux column names in the
    ``init_params`` table input to the PSF photometry objects. [#1656]

  - PSF models output from ``prepare_psf_model`` can now be input into
    the PSF photometry classes. [#1657]

  - Added ``make_psf_model`` function for making a PSF model from a
    2D Astropy model. Compound models are also supported. [#1658]

  - The ``GriddedPSFModel`` oversampling can now be different in the x
    and y directions. The ``oversampling`` attribute is now stored as
    a 1D ``numpy.ndarray`` with two elements. [#1664]

- ``photutils.segmentation``

  - The ``SegmentationImage`` ``make_source_mask`` method now uses a
    much faster implementation of binary dilation. [#1638]

  - Added a ``scale`` keyword to the ``SegmentationImage.to_patches()``
    method to scale the sizes of the polygon patches. [#1641, #1646]

  - Improved the ``SegmentationImage`` ``imshow`` method to ensure that
    labels are plotted with unique colors. [#1649]

  - Added a ``imshow_map`` method to ``SegmentationImage`` for plotting
    segmentation images with a small number of nonconsecutive labels.
    [#1649]

  - Added a ``reset_cmap`` method to ``SegmentationImage`` for resetting
    the colormap to a new random colormap. [#1649]

- ``photutils.utils``

  - Improved the generation of random aperture positions in
    ``ImageDepth``. [#1666]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed an issue where the aperture ``plot`` method ``**kwargs`` were
    not reset to the default values when called multiple times. [#1655]

- ``photutils.psf``

  - Fixed a bug where ``SourceGrouper`` would fail if only one source
    was input. [#1617]

  - Fixed a bug in ``GriddedPSFModel`` ``plot_grid`` where the grid
    could be plotted incorrectly if the input ``xygrid`` was not sorted
    in y then x order. [#1661]

- ``photutils.segmentation``

  - Fixed an issue where ``deblend_sources`` and ``SourceFinder`` would
    raise an error if the ``contrast`` keyword was set to 1 (meaning no
    deblending). [#1636]

  - Fixed an issue where the vertices of the ``SegmentationImage``
    ``polygons`` were shifted by 0.5 pixels in both x and y. [#1646]

API Changes
^^^^^^^^^^^

- The metadata in output tables now contains a timestamp. [#1640]

- The order of the metadata in a table is now preserved when writing to
  a file. [#1640]

- ``photutils.psf``

  - Deprecated the ``prepare_psf_model`` function. Use the new
    ``make_psf_model`` function instead. [#1658]

  - The ``GriddedPSFModel`` now stores the ePSF grid such that it is
    first sorted by y then by x. As a result, the order of the ``data``
    and ``xygrid`` attributes may be different. [#1661]

  - The ``oversampling`` attribute is now stored as a 1D
    ``numpy.ndarray`` with two elements. [#1664]

  - A ``ValueError`` is raised if ``GriddedPSFModel`` is called with x
    and y arrays that have more than 2 dimensions. [#1662]

- ``photutils.segmentation``

  - Removed the deprecated ``kernel`` keyword from ``SourceCatalog``.
    [#1613]


1.9.0 (2023-08-14)
------------------

General
^^^^^^^

- The minimum required Python is now 3.9. [#1569]

- The minimum required NumPy is now 1.22. [#1572]

New Features
^^^^^^^^^^^^

- ``photutils.background``

  - Added ``LocalBackground`` class for computing local backgrounds in a
    circular annulus aperture. [#1556]

- ``photutils.datasets``

  - Added new ``make_test_psf_data`` function. [#1558, #1582, #1585]

- ``photutils.psf``

  - Propagate measurement uncertainties in PSF fitting. [#1543]

  - Added new ``PSFPhotometry`` and ``IterativePSFPhotometry`` classes
    for performing PSF-fitting photometry. [#1558, #1559, #1563, #1566,
    #1567, #1581, #1586, #1590, #1594, #1603, #1604]

  - Added a new ``SourceGrouper`` class. [#1558, #1605]

  - Added a ``GriddedPSFModel`` ``fill_value`` attribute. [#1583]

  - Added a ``grid_from_epsfs`` function to make a ``GriddedPSFModel``
    from ePSFs. [#1596]

  - Added a ``read`` method to ``GriddedPSFModel`` for reading "STDPSF"
    FITS files containing grids of ePSF models. [#1557]

  - Added a ``plot_grid`` method to ``GriddedPSFModel`` for plotting
    ePSF grids. [#1557]

  - Added a ``STDPSFGrid`` class for reading "STDPSF" FITS files
    containing grids of ePSF models and plotting the ePSF grids. [#1557]


Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed a bug in the validation of ``PixelAperture`` positions. [#1553]

API Changes
^^^^^^^^^^^

- ``photutils.psf``

  - Deprecated the PSF photometry classes ``BasicPSFPhotometry``,
    ``IterativelySubtractedPSFPhotometry``, and
    ``DAOPhotPSFPhotometry``. Use the new ``PSFPhotometry`` or
    ``IterativePSFPhotometry`` class instead. [#1578]

  - Deprecated the ``DAOGroup``, ``DBSCANGroup``, and ``GroupStarsBase``
    classes. Use the new ``SourceGrouper`` class instead. [#1578]

  - Deprecated the ``get_grouped_psf_model`` and ``subtract_psf``
    function. [#1578]


1.8.0 (2023-05-17)
------------------

General
^^^^^^^

- The minimum required NumPy is now 1.21. [#1528]

- The minimum required SciPy is now 1.7.0. [#1528]

- The minimum required Matplotlib is now 3.5.0. [#1528]

- The minimum required scikit-image is now 0.19.0. [#1528]

- The minimum required gwcs is now 0.18. [#1528]

New Features
^^^^^^^^^^^^

- ``photutils.profiles``

  - The ``RadialProfile`` and ``CurveOfGrowth`` radial bins can now be
    directly input, which also allows for nonuniform radial spacing.
    [#1540]

Bug Fixes
^^^^^^^^^

- ``photutils.psf``

  - Fixed an issue with the local model cache in ``GriddedPSFModel``,
    significantly improving performance. [#1536]

API Changes
^^^^^^^^^^^

- Removed the deprecated ``axes`` keyword in favor of ``ax`` for
  consistency with other packages. [#1523]

- ``photutils.aperture``

  - Removed the ``ApertureStats`` ``unpack_nddata`` method. [#1537]

- ``photutils.profiles``

  - The API for defining the radial bins for the ``RadialProfile`` and
    ``CurveOfGrowth`` classes was changed. While the new API allows for
    more flexibility, unfortunately, it is not backwards-compatible.
    [#1540]

- ``photutils.segmentation``

  - Removed the deprecated ``kernel`` keyword from ``detect_sources``
    and ``deblend_sources``. [#1524]

  - Deprecated the ``kernel`` keyword in ``SourceCatalog``. [#1525]

  - Removed the deprecated ``outline_segments`` method from
    ``SegmentationImage``. [#1526]

  - The ``SourceCatalog`` ``kron_params`` attribute is no longer
    returned as a ``ndarray``. It is returned as a ``tuple``. [#1531]


1.7.0 (2023-04-05)
------------------

General
^^^^^^^

- The ``rasterio`` and ``shapely`` packages are now optional
  dependencies. [#1509]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Significantly improved the performance of ``aperture_photometry``
    and the ``PixelAperture`` ``do_photometry`` method for large arrays.
    [#1485]

  - Significantly improved the performance of the ``PixelAperture``
    ``area_overlap`` method, especially for large arrays. [#1490]

- ``photutils.profiles``

  - Added a new ``profiles`` subpackage containing ``RadialProfile`` and
    ``CurveOfGrowth`` classes. [#1494, #1496, #1498, #1499]

- ``photutils.psf``

  - Significantly improved the performance of evaluating and fitting
    ``GriddedPSFModel`` instances. [#1503]

- ``photutils.segmentation``

  - Added a ``size`` keyword to the ``SegmentationImage``
    ``make_source_mask`` method. [#1506]

  - Significantly improved the performance of ``SegmentationImage``
    ``make_source_mask`` when using square footprints for source
    dilation. [#1506]

  - Added the ``polygons`` property and ``to_patches`` and
    ``plot_patches`` methods to ``SegmentationImage``. [#1509]

  - Added ``polygon`` keyword to the ``Segment`` class. [#1509]

Bug Fixes
^^^^^^^^^

- ``photutils.centroids``

  - Fixed an issue where ``centroid_quadratic`` would sometimes fail if
    the input data contained NaNs. [#1495]

- ``photutils.detection``

  - Fixed an issue with the starfinders (``DAOStarFinder``,
    ``IRAFStarFinder``, and ``StarFinder``) where an exception was
    raised if ``exclude_border=True`` and there were no detections.
    [#1512].

- ``photutils.isophote``

  - Fixed a bug where the upper harmonics (a3, a4, b3, and b4) had the
    incorrect sign. [#1501]

  - Fixed a bug in the calculation of the upper harmonic errors (a3_err,
    a4_err, b3_err, and b4_err). [#1501].

- ``photutils.psf``

  - Fixed an issue where the PSF-photometry progress bar was not shown.
    [#1517]

  - Fixed an issue where all PSF uncertainties were excluded if the last
    star group had no covariance matrix. [#1519]

- ``photutils.utils``

  - Fixed a bug in the calculation of ``ImageCutout`` ``xyorigin`` when
    using the ``'partial'`` mode when the cutout extended beyond the
    right or top edge. [#1508]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - The ``ApertureStats`` ``local_bkg`` keyword can now be broadcast for
    apertures with multiple positions. [#1504]

- ``photutils.centroids``

  - The ``centroid_sources`` function will now raise an error if the
    cutout mask contains all ``True`` values. [#1516]

- ``photutils.datasets``

  - Removed the deprecated ``load_fermi_image`` function. [#1479]

- ``photutils.psf``

  - Removed the deprecated ``sandbox`` classes ``DiscretePRF`` and
    ``Reproject``. [#1479]

- ``photutils.segmentation``

  - Removed the deprecated ``make_source_mask`` function in favor of the
    ``SegmentationImage.make_source_mask`` method. [#1479]

  - The ``SegmentationImage`` ``imshow`` method now uses "nearest"
    interpolation instead of "none" to avoid rendering issues with some
    backends. [#1507]

  - The ``repr()`` notebook output for the ``Segment`` class now
    includes a SVG polygon representation of the segment if the
    ``rasterio`` and ``shapely`` packages are installed. [#1509]

  - Deprecated the ``SegmentationImage`` ``outline_segments`` method.
    Use the ``plot_patches`` method instead. [#1509]


1.6.0 (2022-12-09)
------------------

General
^^^^^^^

- Following NEP 29, the minimum required Numpy is now 1.20. [#1442]

- The minimum required Matplotlib is now 3.3.0. [#1442]

- The minimum required scikit-image is now 0.18.0. [#1442]

- The minimum required scikit-learn is now 1.0. [#1442]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - The ``ApertureStats`` class now accepts astropy ``NDData`` objects
    as input. [#1409]

  - Improved the performance of aperture photometry by 10-25% (depending
    on the number of aperture positions). [#1438]

- ``photutils.psf``

  - Added a progress bar for fitting PSF photometry [#1426]

  - Added a ``subshape`` keyword to the PSF-fitting classes to define
    the shape over which the PSF is subtracted. [#1477]

- ``photutils.segmentation``

  - Added the ability to slice ``SegmentationImage`` objects. [#1413]

  - Added ``mode`` and ``fill_value`` keywords to ``SourceCatalog``
    ``make_cutouts`` method. [#1420]

  - Added ``segment_area`` source property and ``wcs``,
    ``localbkg_width``, ``apermask_method``, and ``kron_params``
    attributes to ``SourceCatalog``. [#1425]

  - Added the ability to use ``Quantity`` arrays with
    ``detect_threshold``, ``detect_sources``, ``deblend_sources``, and
    ``SourceFinder``. [#1436]

  - The progress bar used when deblending sources now is prepended with
    "Deblending". [#1439]

  - Added "windowed" centroids to ``SourceCatalog``. [#1447, #1468]

  - Added quadratic centroids to ``SourceCatalog``. [#1467, #1469]

  - Added a ``progress_bar`` option to ``SourceCatalog`` for displaying
    progress bars when calculating some source properties. [#1471]

- ``photutils.utils``

  - Added ``xyorigin`` attribute to ``CutoutImage``. [#1419]

  - Added ``ImageDepth`` class. [#1434]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed a bug in the ``PixelAperture`` ``area_overlap`` method so that
    the returned value does not inherit the data units. [#1408]

  - Fixed an issue in ``ApertureStats`` ``get_ids`` for the case when
    the ID numbers are not sorted (due to slicing). [#1423]

- ``photutils.datasets``

  - Fixed a bug in the various ``load`` functions where FITS files were
    not closed. [#1455]

- ``photutils.segmentation``

  - Fixed an issue in the ``SourceCatalog`` ``kron_photometry``,
    ``make_kron_apertures``, and ``plot_kron_apertures`` methods where
    the input minimum Kron and circular radii would not be applied.
    Instead the instance-level minima would always be used. [#1421]

  - Fixed an issue where the ``SourceCatalog`` ``plot_kron_apertures``
    method would raise an error for a scalar ``SourceCatalog``. [#1421]

  - Fixed an issue in ``SourceCatalog`` ``get_labels`` for the case when
    the labels are not sorted (due to slicing). [#1423]

API Changes
^^^^^^^^^^^

- Deprecated ``axes`` keyword in favor of ``ax`` for consistency with
  other packages. [#1432]

- Importing tools from all subpackages now requires including the
  subpackage name.

- ``photutils.aperture``

  - Inputting ``PixelAperture`` positions as an Astropy ``Quantity`` in
    pixel units is no longer allowed. [#1398]

  - Inputting ``SkyAperture`` shape parameters as an Astropy
    ``Quantity`` in pixel units is no longer allowed. [#1398]

  - Removed the deprecated ``BoundingBox`` ``as_patch`` method. [#1462]

- ``photutils.centroids``

  - Removed the deprecated ``oversampling`` keyword in ``centroid_com``.
    [#1398]

- ``photutils.datasets``

  - Deprecated the ``load_fermi_image`` function. [#1455]

- ``photutils.psf``

  - Removed the deprecated ``flux_residual_sigclip`` keyword in
    ``EPSFBuilder``. Use ``sigma_clip`` instead. [#1398]

  - PSF photometry classes will no longer emit a RuntimeWarning if the
    fitted parameter variance is negative. [#1458]

- ``photutils.segmentation``

  - Removed the deprecated ``sigclip_sigma`` and ``sigclip_iters``
    keywords in ``detect_threshold``. Use the ``sigma_clip`` keyword
    instead. [#1398]

  - Removed the ``mask_value``, ``sigclip_sigma``, and ``sigclip_iters``
    keywords in ``detect_threshold``. Use the ``mask`` or ``sigma_clip``
    keywords instead. [#1398]

  - Removed the deprecated the ``filter_fwhm`` and ``filter_size``
    keywords in ``make_source_mask``. Use the ``kernel`` keyword instead.
    [#1398]

  - If ``detection_cat`` is input to ``SourceCatalog``, then the
    detection catalog source centroids and morphological/shape
    properties will be returned instead of calculating them from the
    input data. Also, if ``detection_cat`` is input, then the input
    ``wcs``, ``apermask_method``, and ``kron_params`` keywords will be
    ignored. [#1425]


1.5.0 (2022-07-12)
------------------

General
^^^^^^^

- Added ``tqdm`` as an optional dependency. [#1364]

New Features
^^^^^^^^^^^^

- ``photutils.psf``

  - Added a ``mask`` keyword when calling the PSF-fitting classes.
    [#1350, #1351]

  - The ``EPSFBuilder`` progress bar will use ``tqdm`` if the optional
    package is installed. [#1367]

- ``photutils.segmentation``

  - Added ``SourceFinder`` class, which is a convenience class
    combining ``detect_sources`` and ``deblend_sources``. [#1344]

  - Added a ``sigma_clip`` keyword to ``detect_threshold``. [#1354]

  - Added a ``make_source_mask`` method to ``SegmentationImage``.
    [#1355]

  - Added a ``make_2dgaussian_kernel`` convenience function. [#1356]

  - Allow ``SegmentationImage.make_cmap`` ``background_color`` to be in
    any matplotlib color format. [#1361]

  - Added an ``imshow`` convenience method to ``SegmentationImage``.
    [#1362]

  - Improved performance of ``deblend_sources``. [#1364]

  - Added a ``progress_bar`` keyword to ``deblend_sources``. [#1364]

  - Added a ``'sinh'`` mode to ``deblend_sources``. [#1368]

  - Improved the resetting of cached ``SegmentationImage`` properties so
    that custom (noncached) attributes can be kept. [#1368]

  - Added a ``nproc`` keyword to enable multiprocessing in
    ``deblend_sources`` and ``SourceFinder``. [#1372]

  - Added a ``make_cutouts`` method to ``SourceCatalog`` for making
    custom-shaped cutout images. [#1376]

  - Added the ability to set a minimum unscaled Kron radius in
    ``SourceCatalog``. [#1381]

- ``photutils.utils``

  - Added a ``circular_footprint`` convenience function. [#1355]

  - Added a ``CutoutImage`` class. [#1376]

Bug Fixes
^^^^^^^^^

- ``photutils.psf``

  - Fixed a warning message in ``EPSFFitter``. [#1382]

- ``photutils.segmentation``

  - Fixed an issue in generating watershed markers used for source
    deblending. [#1383]

API Changes
^^^^^^^^^^^

- ``photutils.centroids``

  - Changed the axes order of ``oversampling`` keyword in
    ``centroid_com`` when input as a tuple. [#1358]

  - Deprecated the ``oversampling`` keyword in ``centroid_com``. [#1377]

- ``photutils.psf``

  - Invalid data values (i.e., NaN or inf) are now automatically masked
    when performing PSF fitting. [#1350]

  - Deprecated the ``sandbox`` classes ``DiscretePRF`` and
    ``Reproject``. [#1357]

  - Changed the axes order of ``oversampling`` keywords when input as a
    tuple. [#1358]

  - Removed the unused ``shift_val`` keyword in ``EPSFBuilder`` and
    ``EPSFModel``. [#1377]

  - Renamed the ``flux_residual_sigclip`` keyword (now deprecated) to
    ``sigma_clip`` in ``EPSFBuilder``. [#1378]

  - The ``EPSFBuilder`` progress bar now requires that the optional
    ``tqdm`` package be installed. [#1379]

  - The tools in the PSF package now require keyword-only arguments.
    [#1386]

- ``photutils.segmentation``

  - Removed the deprecated ``circular_aperture`` method from
    ``SourceCatalog``. [#1329]

  - The ``SourceCatalog`` ``plot_kron_apertures`` method now sets a
    default ``kron_apers`` value. [#1346]

  - ``deblend_sources`` no longer allows an array to be input as a
    segmentation image. It must be a ``SegmentationImage`` object.
    [#1347]

  - ``SegmentationImage`` no longer allows array-like input. It must be
    a numpy ``ndarray``. [#1347]

  - Deprecated the ``sigclip_sigma`` and ``sigclip_iters`` keywords in
    ``detect_threshold``. Use the ``sigma_clip`` keyword instead. [#1354]

  - Deprecated the ``make_source_mask`` function in favor of the
    ``SegmentationImage.make_source_mask`` method. [#1355]

  - Deprecated the ``kernel`` keyword in ``detect_sources`` and
    ``deblend_sources``. Instead, if filtering is desired, input a
    convolved image directly into the ``data`` parameter. [#1365]

  - Sources with a data minimum of zero are now treated the same as
    negative minima (i.e., the mode is changed to "linear") for the
    "exponential" deblending mode. [#1368]

  - A single warning (as opposed to 1 per source) is now raised about
    negative/zero minimum data values using the 'exponential' deblending
    mode. The affected labels is available in a new "info" attribute.
    [#1368]

  - If the mode in ``deblend_sources`` is "exponential" or "sinh" and there
    are too many potential deblended sources within a given source
    (watershed markers), a warning will be raised and the mode will be
    changed to "linear". [#1369]

  - The ``SourceCatalog`` ``make_circular_apertures`` and
    ``make_kron_apertures`` methods now return a single aperture
    (instead of a list with one item) for a scalar ``SourceCatalog``.
    [#1376]

  - The ``SourceCatalog`` ``kron_params`` keyword now has an optional
    third item representing the minimum circular radius. [#1381]

  - The ``SourceCatalog`` ``kron_radius`` is now set to the minimum Kron
    radius (the second element of ``kron_params``) if the data or
    radially weighted data sum to zero. [#1381]

- ``photutils.utils``

  - The colormap returned from ``make_random_cmap`` now has colors in
    RGBA format. [#1361]


1.4.0 (2022-03-25)
------------------

General
^^^^^^^

- The minimum required Python is now 3.8. [#1279]

- The minimum required NumPy is now 1.18. [#1279]

- The minimum required Astropy is now 5.0. [#1279]

- The minimum required Matplotlib is now 3.1. [#1279]

- The minimum required scikit-image is now 0.15.0 [#1279]

- The minimum required gwcs is now 0.16.0 [#1279]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added a ``copy`` method to ``Aperture`` objects. [#1304]

  - Added the ability to compare ``Aperture`` objects for equality.
    [#1304]

  - The ``theta`` keyword for ``EllipticalAperture``, ``EllipticalAnnulus``,
    ``RectangularAperture``, and ``RectangularEllipse`` can now be an
    Astropy ``Angle`` or ``Quantity`` in angular units. [#1308]

  - Added an ``ApertureStats`` class for computing statistics of
    unmasked pixels within an aperture. [#1309, #1314, #1315, #1318]

  - Added a ``dtype`` keyword to the ``ApertureMask`` ``to_image``
    method. [#1320]

- ``photutils.background``

  - Added an ``alpha`` keyword to the ``Background2D.plot_meshes``
    method. [#1286]

  - Added a ``clip`` keyword to the ``BkgZoomInterpolator`` class.
    [#1324]

- ``photutils.segmentation``

  - Added ``SegmentationImage`` ``cmap`` attribute containing a default
    colormap. [#1319]

  - Improved the performance of ``SegmentationImage`` and
    ``SourceCatalog``, especially for large data arrays. [#1320]

  - Added a ``convolved_data`` keyword to ``SourceCatalog``. This is
    recommended instead of using the ``kernel`` keyword. [#1321]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed a bug in ``aperture_photometry`` where an error was not raised
    if the data and error arrays have different units. [#1285].

- ``photutils.background``

  - Fixed a bug in ``Background2D`` where using the ``pad`` edge method
    would result in incorrect image padding if only one of the axes needed
    padding. [#1292]

- ``photutils.centroids``

  - Fixed a bug in ``centroid_sources`` where setting ``error``,
    ``xpeak``, or ``ypeak`` to ``None`` would result in an error.
    [#1297]

  - Fixed a bug in ``centroid_quadratic`` where inputting a mask
    would alter the input data array. [#1317]

- ``photutils.segmentation``

  - Fixed a bug in ``SourceCatalog`` where a ``UFuncTypeError`` would
    be raised if the input ``data`` had an integer ``dtype`` [#1312].

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - A ``ValueError`` is now raised if nonpositive sizes are input to
    sky-based apertures. [#1295]

  - The ``BoundingBox.plot()`` method now returns a
    ``matplotlib.patches.Patch`` object. [#1305]

  - Inputting ``PixelAperture`` positions as an Astropy ``Quantity`` in
    pixel units is deprecated. [#1310]

  - Inputting ``SkyAperture`` shape parameters as an Astropy
    ``Quantity`` in pixel units is deprecated. [#1310]

- ``photutils.background``

  - Removed the deprecated ``background_mesh_ma`` and
    ``background_rms_mesh_ma`` ``Background2D`` properties. [#1280]

  - By default, ``BkgZoomInterpolator`` uses ``clip=True`` to prevent
    the interpolation from producing values outside the given input
    range. If backwards-compatibility is needed with older Photutils
    versions, set ``clip=False``. [#1324]

- ``photutils.centroids``

  - Removed the deprecated ``centroid_epsf`` and ``gaussian1d_moments``
    functions. [#1280]

  - Importing tools from the centroids subpackage now requires including
    the subpackage name. [#1280]

- ``photutils.morphology``

  - Importing tools from the morphology subpackage now requires
    including the subpackage name. [#1280]

- ``photutils.segmentation``

  - Removed the deprecated ``source_properties`` function and the
    ``SourceProperties`` and ``LegacySourceCatalog`` classes. [#1280]

  - Removed the deprecated the ``filter_kernel`` keyword in the
    ``detect_sources``, ``deblend_sources``, and ``make_source_mask``
    functions. [#1280]

  - A ``TypeError`` is raised if the input array to
    ``SegmentationImage`` does not have integer type. [#1319]

  - A ``SegmentationImage`` may contain an array of all zeros. [#1319]

  - Deprecated the ``mask_value`` keyword in ``detect_threshold``. Use
    the ``mask`` keyword instead. [#1322]

  - Deprecated the ``filter_fwhm`` and ``filter_size`` keywords in
    ``make_source_mask``. Use the ``kernel`` keyword instead. [#1322]


1.3.0 (2021-12-21)
------------------

General
^^^^^^^

- The metadata in output tables now contains version information for all
  dependencies. [#1274]

New Features
^^^^^^^^^^^^

- ``photutils.centroids``

  - Extra keyword arguments can be input to ``centroid_sources`` that
    are then passed on to the ``centroid_func`` if supported.
    [#1276, #1278]

- ``photutils.segmentation``

  - Added ``copy`` method to ``SourceCatalog``. [#1264]

  - Added ``kron_photometry`` method to ``SourceCatalog``. [#1264]

  - Added ``add_extra_property``, ``remove_extra_property``,
    ``remove_extra_properties``, and ``rename_extra_property`` methods
    and ``extra_properties`` attribute to ``SourceCatalog``. [#1264,
    #1268]

  - Added ``name`` and ``overwrite`` keywords to ``SourceCatalog``
    ``circular_photometry`` and ``fluxfrac_radius`` methods. [#1264]

  - ``SourceCatalog`` ``fluxfrac_radius`` was improved for cases where
    the source flux doesn't monotonically increase with increasing radius.
    [#1264]

  - Added ``meta`` and ``properties`` attributes to ``SourceCatalog``.
    [#1268]

  - The ``SourceCatalog`` output table (using ``to_table``) ``meta``
    dictionary now includes a field for the date/time. [#1268]

  - Added ``SourceCatalog`` ``make_kron_apertures`` method. [#1268]

  - Added ``SourceCatalog`` ``plot_circular_apertures`` and
    ``plot_kron_apertures`` methods. [#1268]

Bug Fixes
^^^^^^^^^

- ``photutils.segmentation``

  - If ``detection_catalog`` is input to ``SourceCatalog`` then the
    detection centroids are used to calculate the ``circular_aperture``,
    ``circular_photometry``, and ``fluxfrac_radius``. [#1264]

  - Units are applied to ``SourceCatalog`` ``circular_photometry``
    output if the input data has units. [#1264]

  - ``SourceCatalog`` ``circular_photometry`` returns scalar values if
    catalog is scalar. [#1264]

  - ``SourceCatalog`` ``fluxfrac_radius`` returns a ``Quantity`` with
    pixel units. [#1264]

  - Fixed a bug where the ``SourceCatalog`` ``detection_catalog`` was
    not indexed/sliced when ``SourceCatalog`` was indexed/sliced. [#1268]

  - ``SourceCatalog`` ``circular_photometry`` now returns NaN for
    completely-masked sources. [#1268]

  - ``SourceCatalog`` ``kron_flux`` is always NaN for sources where
    ``kron_radius`` is NaN. [#1268]

  - ``SourceCatalog`` ``fluxfrac_radius`` now returns NaN if
    ``kron_flux`` is zero. [#1268]

API Changes
^^^^^^^^^^^

- ``photutils.centroids``

  - A ``ValueError`` is now raised in ``centroid_sources`` if the input
    ``xpos`` or ``ypos`` is outside of the input ``data``. [#1276]

  - A ``ValueError`` is now raised in ``centroid_quadratic`` if the input
    ``xpeak`` or ``ypeak`` is outside of the input ``data``. [#1276]

  - NaNs are now returned from ``centroid_sources`` where the centroid
    failed. This is usually due to a ``box_size`` that is too small when
    using a fitting-based centroid function. [#1276]

- ``photutils.segmentation``

  - Renamed the ``SourceCatalog`` ``circular_aperture`` method to
    ``make_circular_apertures``. The old name is deprecated. [#1268]

  - The ``SourceCatalog`` ``kron_params`` keyword must have a minimum
    circular radius that is greater than zero. The default value is now
    1.0. [#1268]

  - ``detect_sources`` now uses ``astropy.convolution.convolve``, which
    allows for masking pixels. [#1269]


1.2.0 (2021-09-23)
------------------

General
^^^^^^^

- The minimum required scipy is now 1.6.0 [#1239]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added a ``mask`` keyword to the ``area_overlap`` method. [#1241]

- ``photutils.background``

  - Improved the performance of ``Background2D`` by up to 10-50% when
    the optional ``bottleneck`` package is installed. [#1232]

  - Added a ``masked`` keyword to the background
    classes ``MeanBackground``, ``MedianBackground``,
    ``ModeEstimatorBackground``, ``MMMBackground``,
    ``SExtractorBackground``, ``BiweightLocationBackground``,
    ``StdBackgroundRMS``, ``MADStdBackgroundRMS``, and
    ``BiweightScaleBackgroundRMS``. [#1232]

  - Enable all background classes to work with ``Quantity`` inputs.
    [#1233]

  - Added a ``markersize`` keyword to the ``Background2D`` method
    ``plot_meshes``. [#1234]

  - Added ``__repr__`` methods to all background classes. [#1236]

  - Added a ``grid_mode`` keyword to ``BkgZoomInterpolator``. [#1239]

- ``photutils.detection``

  - Added a ``xycoords`` keyword to ``DAOStarFinder`` and
    ``IRAFStarFinder``. [#1248]

- ``photutils.psf``

  - Enabled the reuse of an output table from ``BasicPSFPhotometry`` and
    its subclasses as an initial guess for another photometry run. [#1251]

  - Added the ability to skip the ``group_maker`` step by inputing an
    initial guess table with a ``group_id`` column. [#1251]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed a bug when converting between pixel and sky apertures with a
    ``gwcs`` object. [#1221]

- ``photutils.background``

  - Fixed an issue where ``Background2D`` could fail when using the
    ``'pad'`` edge method. [#1227]

- ``photutils.detection``

  - Fixed the ``DAOStarFinder`` import deprecation message. [#1195]

- ``photutils.morphology``

  - Fixed an issue in ``data_properties`` where a scalar background
    input would raise an error. [#1198]

- ``photutils.psf``

  - Fixed an issue in ``prepare_psf_model`` when ``xname`` or ``yname``
    was ``None`` where the model offsets were applied in the wrong
    direction, resulting in the initial photometry guesses not being
    improved by the fit. [#1199]

- ``photutils.segmentation``

  - Fixed an issue in ``SourceCatalog`` where the user-input ``mask``
    was ignored when ``apermask_method='correct'`` for Kron-related
    calculations. [#1210]

  - Fixed an issue in ``SourceCatalog`` where the ``segment`` array
    could incorrectly have units. [#1220]

- ``photutils.utils``

  - Fixed an issue in ``ShepardIDWInterpolator`` to allow its
    initialization with scalar data values and coordinate arrays having
    more than one dimension. [#1226]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - The ``ApertureMask.get_values()`` function now returns an empty
    array if there is no overlap with the data. [#1212]

  - Removed the deprecated ``BoundingBox.slices`` and
    ``PixelAperture.bounding_boxes`` attributes. [#1215]

- ``photutils.background``

  - Invalid data values (i.e., NaN or inf) are now automatically masked
    in ``Background2D``. [#1232]

  - The background classes ``MeanBackground``, ``MedianBackground``,
    ``ModeEstimatorBackground``, ``MMMBackground``,
    ``SExtractorBackground``, ``BiweightLocationBackground``,
    ``StdBackgroundRMS``, ``MADStdBackgroundRMS``, and
    ``BiweightScaleBackgroundRMS`` now return by default a
    ``numpy.ndarray`` with ``np.nan`` values representing masked pixels
    instead of a masked array. A masked array can be returned by setting
    ``masked=True``. [#1232]

  - Deprecated the ``Background2D`` attributes ``background_mesh_ma``
    and ``background_rms_mesh_ma``. They have been renamed to
    ``background_mesh_masked`` and ``background_rms_mesh_masked``.
    [#1232]

  - By default, ``BkgZoomInterpolator`` now uses ``grid_mode=True``.
    For zooming 2D images, this keyword should be set to True,
    which makes the interpolator's behavior consistent with
    ``scipy.ndimage.map_coordinates``, ``skimage.transform.resize``, and
    ``OpenCV (cv2.resize)``. If backwards-compatibility is needed with
    older Photutils versions, set ``grid_mode=False``. [#1239]

- ``photutils.centroids``

  - Deprecated the ``gaussian1d_moments`` and ``centroid_epsf``
    functions. [#1240]

- ``photutils.datasets``

  - Removed the deprecated ``random_state`` keyword in the
    ``apply_poisson_noise``, ``make_noise_image``,
    ``make_random_models_table``, and ``make_random_gaussians_table``
    functions. [#1244]

  - ``make_random_models_table`` and ``make_random_gaussians_table`` now
    return an astropy ``QTable`` with version metadata. [#1247]

- ``photutils.detection``

  - ``DAOStarFinder``, ``IRAFStarFinder``, and ``find_peaks`` now return
    an astropy ``QTable`` with version metadata. [#1247]

  - The ``StarFinder`` ``label`` column was renamed to ``id`` for
    consistency with the other star finder classes. [#1254]

- ``photutils.isophote``

  - The ``Isophote`` ``to_table`` method nows return an astropy
    ``QTable`` with version metadata. [#1247]

- ``photutils.psf``

  - ``BasicPSFPhotometry``, ``IterativelySubtractedPSFPhotometry``, and
    ``DAOPhotPSFPhotometry`` now return an astropy ``QTable`` with
    version metadata. [#1247]

- ``photutils.segmentation``

  - Deprecated the ``filter_kernel`` keyword in the ``detect_sources``,
    ``deblend_sources``, and ``make_source_mask`` functions. It has been
    renamed to simply ``kernel`` for consistency with ``SourceCatalog``.
    [#1242]

  - Removed the deprecated ``random_state`` keyword in the ``make_cmap``
    method. [#1244]

  - The ``SourceCatalog`` ``to_table`` method nows return an astropy
    ``QTable`` with version metadata. [#1247]

- ``photutils.utils``

  - Removed the deprecated ``check_random_state`` function. [#1244]

  - Removed the deprecated ``random_state`` keyword in the
    ``make_random_cmap`` function. [#1244]


1.1.0 (2021-03-20)
------------------

General
^^^^^^^

- The minimum required python is now 3.7. [#1120]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - The ``PixelAperture.plot()`` method now returns a list of
    ``matplotlib.patches.Patch`` objects. [#923]

  - Added an ``area_overlap`` method for ``PixelAperture`` objects that
    gives the overlapping area of the aperture on the data. [#874]

  - Added a ``get_overlap_slices`` method and a ``center`` attribute to
    ``BoundingBox``. [#1157]

  - Added a ``get_values`` method to ``ApertureMask`` that returns a 1D
    array of mask-weighted values. [#1158, #1161]

  - Added ``get_overlap_slices`` method to ``ApertureMask``. [#1165]

- ``photutils.background``

  - The ``Background2D`` class now accepts astropy ``NDData``,
    ``CCDData``, and ``Quantity`` objects as data inputs. [#1140]

- ``photutils.detection``

  - Added a ``StarFinder`` class to detect stars with a user-defined
    kernel. [#1182]

- ``photutils.isophote``

  - Added the ability to specify the output columns in the
    ``IsophoteList`` ``to_table`` method. [#1117]

- ``photutils.psf``

  - The ``EPSFStars`` class is now usable with multiprocessing. [#1152]

  - Slicing ``EPSFStars`` now returns an ``EPSFStars`` instance. [#1185]

- ``photutils.segmentation``

  - Added a modified, significantly faster, ``SourceCatalog`` class.
    [#1170, #1188, #1191]

  - Added ``circular_aperture`` and ``circular_photometry`` methods to
    the ``SourceCatalog`` class. [#1188]

  - Added ``fwhm`` property to the ``SourceCatalog`` class. [#1191]

  - Added ``fluxfrac_radius`` method to the ``SourceCatalog`` class.
    [#1192]

  - Added a ``bbox`` attribute to ``SegmentationImage``. [#1187]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Slicing a scalar ``Aperture`` object now raises an informative error
    message. [#1154]

  - Fixed an issue where ``ApertureMask.multiply`` ``fill_value`` was
    not applied to pixels outside of the aperture mask, but within the
    aperture bounding box. [#1158]

  - Fixed an issue where ``ApertureMask.cutout`` would raise an error
    if ``fill_value`` was nonfinite and the input array was integer
    type. [#1158]

  - Fixed an issue where ``RectangularAnnulus`` with a nondefault
    ``h_in`` would give an incorrect ``ApertureMask``. [#1160]

- ``photutils.isophote``

  - Fix computation of gradient relative error when gradient=0. [#1180]

- ``photutils.psf``

  - Fixed a bug in ``EPSFBuild`` where a warning was raised if the input
    ``smoothing_kernel`` was an ``numpy.ndarray``. [#1146]

  - Fixed a bug that caused photometry to fail on an ``EPSFmodel`` with
    multiple stars in a group. [#1135]

  - Added a fallback ``aperture_radius`` for PSF models without a FWHM
    or sigma attribute, raising a warning. [#740]

- ``photutils.segmentation``

  - Fixed ``SourceProperties`` ``local_background`` to work with
    Quantity data inputs. [#1162]

  - Fixed ``SourceProperties`` ``local_background`` for sources near the
    image edges. [#1162]

  - Fixed ``SourceProperties`` ``kron_radius`` for sources that are
    completely masked. [#1164]

  - Fixed ``SourceProperties`` Kron properties for sources near the
    image edges. [#1167]

  - Fixed ``SourceProperties`` Kron mask correction. [#1167]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - Deprecated the ``BoundingBox`` ``slices`` attribute. Use the
    ``get_overlap_slices`` method instead. [#1157]

- ``photutils.centroids``

  - Removed the deprecated ``fit_2dgaussian`` function and
    ``GaussianConst2D`` class. [#1147]

  - Importing tools from the centroids subpackage without including the
    subpackage name is deprecated. [#1190]

- ``photutils.detection``

  - Importing the ``DAOStarFinder``, ``IRAFStarFinder``, and
    ``StarFinderBase`` classes from the deprecated ``findstars.py``
    module is now deprecated. These classes can be imported using ``from
    photutils.detection import <class>``. [#1173]

  - Importing the ``find_peaks`` function from the deprecated
    ``core.py`` module is now deprecated. This function can be imported
    using ``from photutils.detection import find_peaks``. [#1173]

- ``photutils.morphology``

  - Importing tools from the morphology subpackage without including the
    subpackage name is deprecated. [#1190]

- ``photutils.segmentation``

  - Deprecated the ``"mask_all"`` option in the ``SourceProperties``
    ``kron_params`` keyword. [#1167]

  - Deprecated ``source_properties``, ``SourceProperties``, and
    ``LegacySourceCatalog``.  Use the new ``SourceCatalog`` function
    instead. [#1170]

  - The ``detect_threshold`` function was moved to the ``segmentation``
    subpackage. [#1171]

  - Removed the ability to slice ``SegmentationImage``. Instead slice
    the ``segments`` attribute. [#1187]


1.0.2 (2021-01-20)
------------------

General
^^^^^^^

- ``photutils.background``

  - Improved the performance of ``Background2D`` (e.g., by a factor
    of ~4 with 2048x2048 input arrays when using the default interpolator).
    [#1103, #1108]

Bug Fixes
^^^^^^^^^

- ``photutils.background``

  - Fixed a bug with ``Background2D`` where using ``BkgIDWInterpolator``
    would give incorrect results. [#1104]

- ``photutils.isophote``

  - Corrected calculations of upper harmonics and their errors [#1089]

  - Fixed bug that caused an infinite loop when the sample extracted
    from an image has zero length. [#1129]

  - Fixed a bug where the default ``fixed_parameters`` in
    ``EllipseSample.update()`` were not defined. [#1139]

- ``photutils.psf``

  - Fixed a bug where very incorrect PSF-fitting uncertainties could
    be returned when the astropy fitter did not return fit
    uncertainties. [#1143]

  - Changed the default ``recentering_func`` in ``EPSFBuilder``, to
    avoid convergence issues. [#1144]

- ``photutils.segmentation``

  - Fixed an issue where negative Kron radius values could be returned,
    which would cause an error when calculating Kron fluxes. [#1132]

  - Fixed an issue where an error was raised with
    ``SegmentationImage.remove_border_labels()`` with ``relabel=True``
    when no segments remain. [#1133]


1.0.1 (2020-09-24)
------------------

Bug Fixes
^^^^^^^^^

- ``photutils.psf``

  - Fixed checks on ``oversampling`` factors. [#1086]


1.0.0 (2020-09-22)
------------------

General
^^^^^^^

- The minimum required python is now 3.6. [#952]

- The minimum required Astropy is now 4.0. [#1081]

- The minimum required numpy is now 1.17. [#1079]

- Removed ``astropy-helpers`` and updated the package infrastructure
  as described in Astropy APE 17. [#915]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added ``b_in`` as an optional ellipse annulus keyword. [#1070]

  - Added ``h_in`` as an optional rectangle annulus keyword. [#1070]

- ``photutils.background``

  - Added ``coverage_mask`` and ``fill_value`` keyword options to
    ``Background2D``. [#1061]

- ``photutils.centroids``

  - Added quadratic centroid estimator function
    (``centroid_quadratic``). [#1067]

- ``photutils.psf``

  - Added the ability to use odd oversampling factors in
    ``EPSFBuilder``. [#1076]

- ``photutils.segmentation``

  - Added Kron radius, flux, flux error, and aperture to
    ``SourceProperties``. [#1068]

  - Added local background to ``SourceProperties``. [#1075]

Bug Fixes
^^^^^^^^^

- ``photutils.isophote``

  - Fixed a typo in the calculation of the ``b4`` higher-order
    harmonic coefficient in ``build_ellipse_model``. [#1052]

  - Fixed a bug where ``build_ellipse_model`` falls into an infinite
    loop when the pixel to fit is outside of the image. [#1039]

  - Fixed a bug where ``build_ellipse_model`` falls into an infinite
    loop under certain image/parameters input combinations. [#1056]

- ``photutils.psf``

  - Fixed a bug in ``subtract_psf`` caused by using a fill_value of
    np.nan with an integer input array. [#1062]

- ``photutils.segmentation``

  - Fixed a bug where ``source_properties`` would fail with unitless
    ``gwcs.wcs.WCS`` objects. [#1020]

- ``photutils.utils``

  - The ``effective_gain`` parameter in ``calc_total_error`` can now
    be zero (or contain zero values). [#1019]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - Aperture pixel positions can no longer be shaped as 2xN. [#953]

  - Removed the deprecated ``units`` keyword in ``aperture_photometry``
    and ``PixelAperture.do_photometry``. [#953]

  - ``PrimaryHDU``, ``ImageHDU``, and ``HDUList`` can no longer be
    input to ``aperture_photometry``. [#953]

  - Removed the deprecated the Aperture ``mask_area`` method. [#953]

  - Removed the deprecated Aperture plot keywords ``ax`` and
    ``indices``. [#953]

- ``photutils.background``

  - Removed the deprecated ``ax`` keyword in
    ``Background2D.plot_meshes``. [#953]

  - ``Background2D`` keyword options can not be input as positional
    arguments. [#1061]

- ``photutils.centroids``

  - ``centroid_1dg``, ``centroid_2dg``, ``gaussian1d_moments``,
    ``fit_2dgaussian``, and ``GaussianConst2D`` have been moved to a new
    ``photutils.centroids.gaussian`` module. [#1064]

  - Deprecated ``fit_2dgaussian`` and ``GaussianConst2D``. [#1064]

- ``photutils.datasets``

  - Removed the deprecated ``type`` keyword in ``make_noise_image``.
    [#953]

  - Renamed the ``random_state`` keyword (deprecated) to
    ``seed`` in ``apply_poisson_noise``, ``make_noise_image``,
    ``make_random_models_table``, and ``make_random_gaussians_table``
    functions. [#1080]

- ``photutils.detection``

  - Removed the deprecated ``snr`` keyword in ``detect_threshold``.
    [#953]

- ``photutils.psf``

  - Added ``flux_residual_sigclip`` as an input parameter, allowing for
    custom sigma clipping options in ``EPSFBuilder``. [#984]

  - Added ``extra_output_cols`` as a parameter to
    ``BasicPSFPhotometry``, ``IterativelySubtractedPSFPhotometry`` and
    ``DAOPhotPSFPhotometry``. [#745]

- ``photutils.segmentation``

  - Removed the deprecated ``SegmentationImage`` methods ``cmap`` and
    ``relabel``. [#953]

  - Removed the deprecated ``SourceProperties`` ``values`` and ``coords``
    attributes. [#953]

  - Removed the deprecated ``xmin/ymin`` and ``xmax/ymax`` properties.
    [#953]

  - Removed the deprecated ``snr`` and ``mask_value`` keywords in
    ``make_source_mask``. [#953]

  - Renamed the ``random_state`` keyword (deprecated) to ``seed`` in the
    ``make_cmap`` method. [#1080]

- ``photutils.utils``

  - Removed the deprecated ``random_cmap``, ``mask_to_mirrored_num``,
    ``get_version_info``, ``filter_data``, and ``std_blocksum``
    functions. [#953]

  - Removed the deprecated ``wcs_helpers`` functions
    ``pixel_scale_angle_at_skycoord``, ``assert_angle_or_pixel``,
    ``assert_angle``, and ``pixel_to_icrs_coords``. [#953]

  - Deprecated the ``check_random_state`` function. [#1080]

  - Renamed the ``random_state`` keyword (deprecated) to ``seed`` in the
    ``make_random_cmap`` function. [#1080]


0.7.2 (2019-12-09)
------------------

Bug Fixes
^^^^^^^^^

- ``photutils.isophote``

  - Fixed computation of upper harmonics ``a3``, ``b3``, ``a4``, and
    ``b4`` in the ellipse fitting algorithm. [#1008]

- ``photutils.psf``

  - Fix to algorithm in ``EPSFBuilder``, causing issues where ePSFs
    failed to build. [#974]

  - Fix to ``IterativelySubtractedPSFPhotometry`` where an error could
    be thrown when a ``Finder`` was passed which did not return
    ``None`` if no sources were found. [#986]

  - Fix to ``centroid_epsf`` where the wrong oversampling factor was
    used along the y-axis. [#1002]


0.7.1 (2019-10-09)
------------------

Bug Fixes
^^^^^^^^^

- ``photutils.psf``

  - Fix to ``IterativelySubtractedPSFPhotometry`` where the residual
    image was not initialized when ``bkg_estimator`` was not supplied.
    [#942]

- ``photutils.segmentation``

  - Fixed a labeling bug in ``deblend_sources``. [#961]

  - Fixed an issue in ``source_properties`` when the input ``data``
    is a ``Quantity`` array. [#963]


0.7 (2019-08-14)
----------------

General
^^^^^^^

- Any WCS object that supports the `astropy shared interface for WCS
  <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ is now
  supported. [#899]

- Added a new ``photutils.__citation__`` and ``photutils.__bibtex__``
  attributes which give a citation for photutils in bibtex format. [#926]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added parameter validation for all aperture classes. [#846]

  - Added ``from_float``, ``as_artist``, ``union`` and
    ``intersection`` methods to ``BoundingBox`` class. [#851]

  - Added ``shape`` and ``isscalar`` properties to Aperture objects.
    [#852]

  - Significantly improved the performance (~10-20 times faster) of
    aperture photometry, especially when using ``errors`` and
    ``Quantity`` inputs with many aperture positions. [#861]

  - ``aperture_photometry`` now supports ``NDData`` with
    ``StdDevUncertainty`` to input errors. [#866]

  - The ``mode`` keyword in the ``to_sky`` and ``to_pixel`` aperture
    methods was removed to implement the shared WCS interface.  All
    WCS transforms now include distortions (if present). [#899]

- ``photutils.datasets``

  - Added ``make_gwcs`` function to create an example ``gwcs.wcs.WCS``
    object. [#871]

- ``photutils.isophote``

  - Significantly improved the performance (~5 times faster) of
    ellipse fitting. [#826]

  - Added the ability to individually fix the ellipse-fitting
    parameters. [#922]

- ``photutils.psf``

  - Added new centroiding function ``centroid_epsf``. [#816]

- ``photutils.segmentation``

  - Significantly improved the performance of relabeling in
    segmentation images (e.g., ``remove_labels``, ``keep_labels``).
    [#810]

  - Added new ``background_area`` attribute to ``SegmentationImage``.
    [#825]

  - Added new ``data_ma`` attribute to ``Segment``. [#825]

  - Added new ``SegmentationImage`` methods:  ``find_index``,
    ``find_indices``, ``find_areas``, ``check_label``, ``keep_label``,
    ``remove_label``, and ``reassign_labels``. [#825]

  - Added ``__repr__`` and ``__str__`` methods to
    ``SegmentationImage``. [#825]

  - Added ``slices``, ``indices``, and ``filtered_data_cutout_ma``
    attributes to ``SourceProperties``. [#858]

  - Added ``__repr__`` and ``__str__`` methods to ``SourceProperties``
    and ``SourceCatalog``. [#858]

  - Significantly improved the performance of calculating the
    ``background_at_centroid`` property in ``SourceCatalog``. [#863]

  - Added the ``gini`` source property representing the Gini
    coefficient. [#864]

  - Cached (lazy) properties can now be reset in ``SegmentationImage``
    subclasses. [#916]

  - Significantly improved the performance of ``deblend_sources``.  It
    is ~40-50% faster for large images (e.g., 4k x 4k) with a few
    thousand of sources. [#924]

- ``photutils.utils``

  - Added ``NoDetectionsWarning`` class. [#836]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed an issue where the ``ApertureMask.cutout`` method would drop
    the data units when ``copy=True``. [#842]

  - Fixed a corner-case issue where aperture photometry would return
    NaN for nonfinite data values outside the aperture but within the
    aperture bounding box. [#843]

  - Fixed an issue where the ``celestial_center`` column (for sky
    apertures) would be a length-1 array containing a ``SkyCoord``
    object instead of a length-1 ``SkyCoord`` object. [#844]

- ``photutils.isophote``

  - Fixed an issue where the linear fitting mode was not working.
    [#912]

  - Fixed the radial gradient computation [#934].

- ``photutils.psf``

  - Fixed a bug in the ``EPSFStar`` ``register_epsf`` and
    ``compute_residual_image`` computations. [#885]

  - A ValueError is raised if ``aperture_radius`` is not input and
    cannot be determined from the input ``psf_model``. [#903]

  - Fixed normalization of ePSF model, now correctly normalizing on
    undersampled pixel grid. [#817]

- ``photutils.segmentation``

  - Fixed an issue where ``deblend_sources`` could fail for sources
    with labels that are a power of 2 and greater than 255. [#806]

  - ``SourceProperties`` and ``source_properties`` will no longer
    raise an exception if a source is completely masked. [#822]

  - Fixed an issue in ``SourceProperties`` and ``source_properties``
    where inf values in the data array were not automatically masked.
    [#822]

  - ``error`` and ``background`` arrays are now always masked
    identically to the input ``data``. [#822]

  - Fixed the ``perimeter`` property to take into account the source
    mask. [#822]

  - Fixed the ``background_at_centroid`` source property to use
    bilinear interpolation. [#822]

  - Fixed ``SegmentationImage`` ``outline_segments`` to include
    outlines along the image boundaries. [#825]

  - Fixed ``SegmentationImage.is_consecutive`` to return ``True`` only
    if the labels are consecutive and start with label=1. [#886]

  - Fixed a bug in ``deblend_sources`` where sources could be
    deblended too much when ``connectivity=8``. [#890]

  - Fixed a bug in ``deblend_sources`` where the ``contrast``
    parameter had little effect if the original segment contained
    three or more sources. [#890]

- ``photutils.utils``

  - Fixed a bug in ``filter_data`` where units were dropped for data
    ``Quantity`` objects. [#872]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - Deprecated inputting aperture pixel positions shaped as 2xN.
    [#847]

  - Renamed the ``celestial_center`` column to ``sky_center`` in the
    ``aperture_photometry`` output table. [#848]

  - Aperture objects defined with a single (x, y) position (input as
    1D) are now considered scalar objects, which can be checked with
    the new ``isscalar`` Aperture property. [#852]

  - Nonscalar Aperture objects can now be indexed, sliced, and
    iterated. [#852]

  - Scalar Aperture objects now return scalar ``positions`` and
    ``bounding_boxes`` properties and its ``to_mask`` method returns
    an ``ApertureMask`` object instead of a length-1 list containing
    an ``ApertureMask``. [#852]

  - Deprecated the Aperture ``mask_area`` method. [#853]

  - Aperture ``area`` is now an attribute instead of a method. [#854]

  - The Aperture plot keyword ``ax`` was deprecated and renamed to
    ``axes``. [#854]

  - Deprecated the ``units`` keyword in ``aperture_photometry``
    and the ``PixelAperture.do_photometry`` method. [#866, #861]

  - Deprecated ``PrimaryHDU``, ``ImageHDU``, and ``HDUList`` inputs
    to ``aperture_photometry``. [#867]

  - The ``aperture_photometry`` function moved to a new
    ``photutils.aperture.photometry`` module. [#876]

  - Renamed the ``bounding_boxes`` attribute for pixel-based apertures
    to ``bbox`` for consistency. [#896]

  - Deprecated the ``BoundingBox`` ``as_patch`` method (instead use
    ``as_artist``). [#851]

- ``photutils.background``

  - The ``Background2D`` ``plot_meshes`` keyword ``ax`` was deprecated
    and renamed to ``axes``. [#854]

- ``photutils.datasets``

  - The ``make_noise_image`` ``type`` keyword was deprecated and
    renamed to ``distribution``. [#877]

- ``photutils.detection``

  - Removed deprecated ``subpixel`` keyword for ``find_peaks``. [#835]

  - ``DAOStarFinder``, ``IRAFStarFinder``, and ``find_peaks`` now return
    ``None`` if no source/peaks are found.  Also, for this case a
    ``NoDetectionsWarning`` is issued. [#836]

  - Renamed the ``snr`` (deprecated) keyword to ``nsigma`` in
    ``detect_threshold``. [#917]

- ``photutils.isophote``

  - Isophote central values and intensity gradients are now returned
    to the output table. [#892]

  - The ``EllipseSample`` ``update`` method now needs to know the
    fix/fit state of each individual parameter.  This can be passed to
    it via a ``Geometry`` instance, e.g., ``update(geometry.fix)``.
    [#922]

- ``photutils.psf``

  - ``FittableImageModel`` and subclasses now allow for different
    ``oversampling`` factors to be specified in the x and y
    directions. [#834]

  - Removed ``pixel_scale`` keyword from ``EPSFStar``, ``EPSFBuilder``,
    and ``EPSFModel``. [#815]

  - Added ``oversampling`` keyword to ``centroid_com``. [#816]

  - Removed deprecated ``Star``, ``Stars``, and ``LinkedStar``
    classes. [#894]

  - Removed ``recentering_boxsize`` and ``center_accuracy`` keywords
    and added ``norm_radius`` and ``shift_value`` keywords in
    ``EPSFBuilder``. [#817]

  - Added ``norm_radius`` and ``shift_value`` keywords to
    ``EPSFModel``. [#817]

- ``photutils.segmentation``

  - Removed deprecated ``SegmentationImage`` attributes
    ``data_masked``, ``max``, and ``is_sequential``  and methods
    ``area`` and ``relabel_sequential``. [#825]

  - Renamed ``SegmentationImage`` methods ``cmap`` (deprecated) to
    ``make_cmap`` and ``relabel`` (deprecated) to ``reassign_label``.
    The new ``reassign_label`` method gains a ``relabel`` keyword.
    [#825]

  - The ``SegmentationImage`` ``segments`` and ``slices`` attributes
    now have the same length as ``labels`` (no ``None`` placeholders).
    [#825]

  - ``detect_sources`` now returns ``None`` if no sources are found.
    Also, for this case a ``NoDetectionsWarning`` is issued. [#836]

  - The ``SegmentationImage`` input ``data`` array must contain at
    least one nonzero pixel and must not contain any nonfinite values.
    [#836]

  - A ``ValueError`` is raised if an empty list is input into
    ``SourceCatalog`` or no valid sources are defined in
    ``source_properties``. [#836]

  - Deprecated the ``values`` and ``coords`` attributes in
    ``SourceProperties``. [#858]

  - Deprecated the unused ``mask_value`` keyword in
    ``make_source_mask``. [#858]

  - The ``bbox`` property now returns a ``BoundingBox`` instance.
    [#863]

  - The ``xmin/ymin`` and ``xmax/ymax`` properties have been
    deprecated with the replacements having a ``bbox_`` prefix (e.g.,
    ``bbox_xmin``). [#863]

  - The ``orientation`` property is now returned as a ``Quantity``
    instance in units of degrees. [#863]

  - Renamed the ``snr`` (deprecated) keyword to ``nsigma`` in
    ``make_source_mask``. [#917]

- ``photutils.utils``

  - Renamed ``random_cmap`` to ``make_random_cmap``. [#825]

  - Removed deprecated ``cutout_footprint`` function. [#835]

  - Deprecated the ``wcs_helpers`` functions
    ``pixel_scale_angle_at_skycoord``, ``assert_angle_or_pixel``,
    ``assert_angle``, and ``pixel_to_icrs_coords``. [#846]

  - Removed deprecated ``interpolate_masked_data`` function. [#895]

  - Deprecated the ``mask_to_mirrored_num`` function. [#895]

  - Deprecated the ``get_version_info``, ``filter_data``, and
    ``std_blocksum`` functions. [#918]


0.6 (2018-12-11)
----------------

General
^^^^^^^

- Versions of Numpy <1.11 are no longer supported. [#783]

New Features
^^^^^^^^^^^^

- ``photutils.detection``

  - ``DAOStarFinder`` and ``IRAFStarFinder`` gain two new parameters:
    ``brightest`` to keep the top ``brightest`` (based on the flux)
    objects in the returned catalog (after all other filtering has
    been applied) and ``peakmax`` to exclude sources with peak pixel
    values larger or equal to ``peakmax``. [#750]

  - Added a ``mask`` keyword to ``DAOStarFinder`` and
    ``IRAFStarFinder`` that can be used to mask regions of the input
    image.  [#759]

- ``photutils.psf``

  - The ``Star``, ``Stars``, and ``LinkedStars`` classes are now
    deprecated and have been renamed ``EPSFStar``, ``EPSFStars``, and
    ``LinkedEPSFStars``, respectively. [#727]

  - Added a ``GriddedPSFModel`` class for spatially-dependent PSFs.
    [#772]

  - The ``pixel_scale`` keyword in ``EPSFStar``, ``EPSFBuilder`` and
    ``EPSFModel`` is now deprecated.  Use the ``oversampling`` keyword
    instead. [#780]

API Changes
^^^^^^^^^^^

- ``photutils.detection``

  - The ``find_peaks`` function now returns an empty
    ``astropy.table.Table`` instead of an empty list if the input data
    is an array of constant values. [#709]

  - The ``find_peaks`` function will no longer issue a RuntimeWarning
    if the input data contains NaNs. [#712]

  - If no sources/peaks are found, ``DAOStarFinder``,
    ``IRAFStarFinder``, and ``find_peaks`` now will return an empty
    table with column names and types. [#758, #762]

- ``photutils.psf``

  - The ``photutils.psf.funcs.py`` module was renamed
    ``photutils.psf.utils.py``. The ``prepare_psf_model`` and
    ``get_grouped_psf_model`` functions were also moved to this new
    ``utils.py`` module.  [#777]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - If a single aperture is input as a list into the
    ``aperture_photometry`` function, then the output columns will be
    called ``aperture_sum_0`` and ``aperture_sum_err_0`` (if errors
    are used).  Previously these column names did not have the
    trailing "_0". [#779]

- ``photutils.segmentation``

  - Fixed a bug in the computation of ``sky_bbox_ul``,
    ``sky_bbox_lr``, ``sky_bbox_ur`` in the ``SourceCatalog``. [#716]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Updated background and detection functions that call
  ``astropy.stats.SigmaClip`` or ``astropy.stats.sigma_clipped_stats``
  to support both their ``iters`` (for astropy < 3.1) and ``maxiters``
  keywords. [#726]


0.5 (2018-08-06)
----------------

General
^^^^^^^

- Versions of Python <3.5 are no longer supported. [#702, #703]

- Versions of Numpy <1.10 are no longer supported. [#697, #703]

- Versions of Pytest <3.1 are no longer supported. [#702]

- ``pytest-astropy`` is now required to run the test suite. [#702, #703]

- The documentation build now uses the Sphinx configuration from
  ``sphinx-astropy`` rather than from ``astropy-helpers``. [#702]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added ``plot`` and ``to_aperture`` methods to ``BoundingBox``. [#662]

  - Added default theta value for elliptical and rectangular
    apertures. [#674]

- ``photutils.centroids``

  - Added a ``centroid_sources`` function to calculate centroid of
    many sources in a single image. [#656]

  - An n-dimensional array can now be input into the ``centroid_com``
    function. [#685]

- ``photutils.datasets``

  - Added a ``load_simulated_hst_star_image`` function to load a
    simulated HST WFC3/IR F160W image of stars. [#695]

- ``photutils.detection``

  - Added a ``centroid_func`` keyword to ``find_peaks``.  The
    ``subpixels`` keyword is now deprecated. [#656]

  - The ``find_peaks`` function now returns ``SkyCoord`` objects in
    the table instead of separate RA and Dec. columns. [#656]

  - The ``find_peaks`` function now returns an empty Table and issues
    a warning when no peaks are found. [#668]

- ``photutils.psf``

  - Added tools to build and fit an effective PSF (``EPSFBuilder`` and
    ``EPSFFitter``). [#695]

  - Added ``extract_stars`` function to extract cutouts of stars used
    to build an ePSF. [#695]

  - Added ``EPSFModel`` class to hold a fittable ePSF model. [#695]

- ``photutils.segmentation``

  - Added a ``mask`` keyword to the ``detect_sources`` function. [#621]

  - Renamed ``SegmentationImage`` ``max`` attribute to ``max_label``.
    ``max`` is deprecated. [#662]

  - Added a ``Segment`` class to hold the cutout image and properties
    of single labeled region (source segment). [#662]

  - Deprecated the ``SegmentationImage`` ``area`` method.  Instead,
    use the ``areas`` attribute. [#662]

  - Renamed ``SegmentationImage`` ``data_masked`` attribute to
    ``data_ma``.  ``data_masked`` is deprecated. [#662]

  - Renamed ``SegmentationImage`` ``is_sequential`` attribute to
    ``is_consecutive``.  ``is_sequential`` is deprecated. [#662]

  - Renamed ``SegmentationImage`` ``relabel_sequential`` attribute to
    ``relabel_consecutive``.  ``relabel_sequential`` is deprecated.
    [#662]

  - Added a ``missing_labels`` property to ``SegmentationImage``.
    [#662]

  - Added a ``check_labels`` method to ``SegmentationImage``.  The
    ``check_label`` method is deprecated. [#662]

- ``photutils.utils``

  - Deprecated the ``cutout_footprint`` function. [#656]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed a bug where quantity inputs to the aperture classes would
    sometimes fail. [#693]

- ``photutils.detection``

  - Fixed an issue in ``detect_sources`` where in some cases sources
    with a size less than ``npixels`` could be returned. [#663]

  - Fixed an issue in ``DAOStarFinder`` where in some cases a few too
    many sources could be returned. [#671]

- ``photutils.isophote``

  - Fixed a bug where isophote fitting would fail when the initial
    center was not specified for an image with an elongated aspect
    ratio. [#673]

- ``photutils.segmentation``

  - Fixed ``deblend_sources`` when other sources are in the
    neighborhood. [#617]

  - Fixed ``source_properties`` to handle the case where the data
    contain one or more NaNs. [#658]

  - Fixed an issue with ``deblend_sources`` where sources were not
    deblended where the data contain one or more NaNs. [#658]

  - Fixed the ``SegmentationImage`` ``areas`` attribute to not include
    the zero (background) label. [#662]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``photutils.isophote``

  - Corrected the units for isophote ``sarea`` in the documentation. [#657]


0.4 (2017-10-30)
----------------

General
^^^^^^^

- Dropped python 3.3 support. [#542]

- Dropped numpy 1.8 support. Minimal required version is now numpy
  1.9. [#542]

- Dropped support for astropy 1.x versions.  Minimal required version
  is now astropy 2.0. [#575]

- Dropped scipy 0.15 support.  Minimal required version is now scipy
  0.16. [#576]

- Explicitly require six as dependency. [#601]

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added ``BoundingBox`` class, used when defining apertures. [#481]

  - Apertures now have ``__repr__`` and ``__str__`` defined. [#493]

  - Improved plotting of annulus apertures using Bezier curves. [#494]

  - Rectangular apertures now use the true minimal bounding box. [#507]

  - Elliptical apertures now use the true minimal bounding box. [#508]

  - Added a ``to_sky`` method for pixel apertures. [#512]

- ``photutils.background``

  - Mesh rejection now also applies to pixels that are masked during
    sigma clipping. [#544]

- ``photutils.datasets``

  - Added new ``make_wcs`` and ``make_imagehdu`` functions. [#527]

  - Added new ``show_progress`` keyword to the ``load_*`` functions.
    [#590]

- ``photutils.isophote``

  - Added a new ``photutils.isophote`` subpackage to provide tools to
    fit elliptical isophotes to a galaxy image. [#532, #603]

- ``photutils.segmentation``

  - Added a ``cmap`` method to ``SegmentationImage`` to generate a
    random matplotlib colormap. [#513]

  - Added ``sky_centroid`` and ``sky_centroid_icrs`` source
    properties. [#592]

  - Added new source properties representing the sky coordinates of
    the bounding box corner vertices (``sky_bbox_ll``, ``sky_bbox_ul``
    ``sky_bbox_lr``, and ``sky_bbox_ur``). [#592]

  - Added new ``SourceCatalog`` class to hold the list of
    ``SourceProperties``. [#608]

  - The ``properties_table`` function is now deprecated.  Use the
    ``SourceCatalog.to_table()`` method instead. [#608]

- ``photutils.psf``

  - Uncertainties on fitted parameters are added to the final table. [#516]

  - Fitted results of any free parameter are added to the final table. [#471]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - The ``ApertureMask`` ``apply()`` method has been renamed to
    ``multiply()``. [#481].

  - The ``ApertureMask`` input parameter was renamed from ``mask`` to
    ``data``. [#548]

  - Removed the ``pixelwise_errors`` keyword from
    ``aperture_photometry``. [#489]

- ``photutils.background``

  - The ``Background2D`` keywords ``exclude_mesh_method`` and
    ``exclude_mesh_percentile`` were removed in favor of a single
    keyword called ``exclude_percentile``. [#544]

  - Renamed ``BiweightMidvarianceBackgroundRMS`` to
    ``BiweightScaleBackgroundRMS``. [#547]

  - Removed the ``SigmaClip`` class.  ``astropy.stats.SigmaClip`` is
    a direct replacement. [#569]

- ``photutils.datasets``

  - The ``make_poisson_noise`` function was renamed to
    ``apply_poisson_noise``.  [#527]

  - The ``make_random_gaussians`` function was renamed to
    ``make_random_gaussians_table``.  The parameter ranges
    must now be input as a dictionary.  [#527]

  - The ``make_gaussian_sources`` function was renamed to
    ``make_gaussian_sources_image``. [#527]

  - The ``make_random_models`` function was renamed to
    ``make_random_models_table``. [#527]

  - The ``make_model_sources`` function was renamed to
    ``make_model_sources_image``. [#527]

  - The ``unit``, ``hdu``, ``wcs``, and ``wcsheader`` keywords in
    ``photutils.datasets`` functions were removed. [#527]

  - ``'photutils-datasets'`` was added as an optional ``location`` in
    the ``get_path`` function. This option is used as a fallback in
    case the ``'remote'`` location (astropy data server) fails.
    [#589]

- ``photutils.detection``

  - The ``daofind`` and ``irafstarfinder`` functions were removed.
    [#588]

- ``photutils.psf``

  - ``IterativelySubtractedPSFPhotometry`` issues a "no sources
    detected" warning only on the first iteration, if applicable.
    [#566]

- ``photutils.segmentation``

  - The ``'icrs_centroid'``, ``'ra_icrs_centroid'``, and
    ``'dec_icrs_centroid'`` source properties are deprecated and are no
    longer default columns returned by ``properties_table``. [#592]

  - The ``properties_table`` function now returns a ``QTable``. [#592]

- ``photutils.utils``

  - The ``background_color`` keyword was removed from the
    ``random_cmap`` function. [#528]

  - Deprecated unused ``interpolate_masked_data()``. [#526, #611]

Bug Fixes
^^^^^^^^^

- ``photutils.segmentation``

  - Fixed ``deblend_sources`` so that it correctly deblends multiple
    sources. [#572]

  - Fixed a bug in calculation of the ``sky_centroid_icrs`` (and
    deprecated ``icrs_centroid``) property where the incorrect pixel
    origin was being passed. [#592]

- ``photutils.utils``

  - Added a check that ``data`` and ``bkg_error`` have the same units
    in ``calc_total_error``. [#537]


0.3.2 (2017-03-31)
------------------

General
^^^^^^^

- Fixed file permissions in the released source distribution.


0.3.1 (2017-03-02)
------------------

General
^^^^^^^

- Dropped numpy 1.7 support. Minimal required version is now numpy
  1.8. [#327]

- ``photutils.datasets``

  - The ``load_*`` functions that use remote data now retrieve the
    data from ``data.astropy.org`` (the astropy data repository).
    [#472]

Bug Fixes
^^^^^^^^^

- ``photutils.background``

  - Fixed issue with ``Background2D`` with ``edge_method='pad'`` that
    occurred when unequal padding needed to be applied to each axis.
    [#498]

  - Fixed issue with ``Background2D`` that occurred when zero padding
    needed to apply along only one axis. [#500]

- ``photutils.geometry``

  - Fixed a bug in ``circular_overlap_grid`` affecting 32-bit machines
    that could cause errors circular aperture photometry. [#475]

- ``photutils.psf``

  - Fixed a bug in how ``FittableImageModel`` represents its center.
    [#460]

  -  Fix bug which modified user's input table when doing forced
     photometry. [#485]


0.3 (2016-11-06)
----------------

New Features
^^^^^^^^^^^^

- ``photutils.aperture``

  - Added new ``origin`` keyword to aperture ``plot`` methods. [#395]

  - Added new ``id`` column to ``aperture_photometry`` output table. [#446]

  - Added ``__len__`` method for aperture classes. [#446]

  - Added new ``to_mask`` method to ``PixelAperture`` classes. [#453]

  - Added new ``ApertureMask`` class to generate masks from apertures.
    [#453]

  - Added new ``mask_area()`` method to ``PixelAperture`` classes.
    [#453]

  - The ``aperture_photometry()`` function now accepts a list of
    aperture objects. [#454]

- ``photutils.background``

  - Added new ``MeanBackground``, ``MedianBackground``,
    ``MMMBackground``, ``SExtractorBackground``,
    ``BiweightLocationBackground``, ``StdBackgroundRMS``,
    ``MADStdBackgroundRMS``, and ``BiweightMidvarianceBackgroundRMS``
    classes. [#370]

  - Added ``axis`` keyword to new background classes. [#392]

  - Added new ``removed_masked``, ``meshpix_threshold``, and
    ``edge_method`` keywords for the 2D background classes. [#355]

  - Added new ``std_blocksum`` function. [#355]

  - Added new ``SigmaClip`` class. [#423]

  - Added new ``BkgZoomInterpolator`` and ``BkgIDWInterpolator``
    classes. [#437]

- ``photutils.datasets``

  - Added ``load_irac_psf`` function. [#403]

- ``photutils.detection``

  - Added new ``make_source_mask`` convenience function. [#355]

  - Added ``filter_data`` function. [#398]

  - Added ``DAOStarFinder`` and ``IRAFStarFinder`` as OOP interfaces for
    ``daofind`` and ``irafstarfinder``, respectively, which are now
    deprecated. [#379]

- ``photutils.psf``

  - Added ``BasicPSFPhotometry``, ``IterativelySubtractedPSFPhotometry``, and
    ``DAOPhotPSFPhotometry`` classes to perform PSF photometry in
    crowded fields. [#427]

  - Added ``DAOGroup`` and ``DBSCANGroup`` classes for grouping overlapping
    sources. [#369]

- ``photutils.psf_match``

  - Added ``create_matching_kernel`` and ``resize_psf`` functions.  Also,
    added ``CosineBellWindow``, ``HanningWindow``,
    ``SplitCosineBellWindow``, ``TopHatWindow``, and ``TukeyWindow``
    classes. [#403]

- ``photutils.segmentation``

  - Created new ``photutils.segmentation`` subpackage. [#442]

  - Added ``copy`` and ``area`` methods and an ``areas`` property to
    ``SegmentationImage``. [#331]

API Changes
^^^^^^^^^^^

- ``photutils.aperture``

  - Removed the ``effective_gain`` keyword from
    ``aperture_photometry``.  Users must now input the total error,
    which can be calculated using the ``calc_total_error`` function.
    [#368]

  - ``aperture_photometry`` now outputs a ``QTable``. [#446]

  - Renamed ``source_id`` keyword to ``indices`` in the aperture
    ``plot()`` method. [#453]

  - Added ``mask`` and ``unit`` keywords to aperture
    ``do_photometry()`` methods.  [#453]

- ``photutils.background``

  - For the background classes, the ``filter_shape`` keyword was
    renamed to ``filter_size``.  The ``background_low_res`` and
    ``background_rms_low_res`` class attributes were renamed to
    ``background_mesh`` and ``background_rms_mesh``, respectively.
    [#355, #437]

  - The ``Background2D`` ``method`` and ``backfunc`` keywords have
    been removed.  In its place one can input callable objects via the
    ``sigma_clip``, ``bkg_estimator``, and ``bkgrms_estimator``
    keywords. [#437]

  - The interpolator to be used by the ``Background2D`` class can be
    input as a callable object via the new ``interpolator`` keyword.
    [#437]

- ``photutils.centroids``

  - Created ``photutils.centroids`` subpackage, which contains the
    ``centroid_com``, ``centroid_1dg``, and ``centroid_2dg``
    functions.  These functions now return a two-element numpy
    ndarray.  [#428]

- ``photutils.detection``

  - Changed finding algorithm implementations (``daofind`` and
    ``starfind``) from functional to object-oriented style. Deprecated
    old style. [#379]

- ``photutils.morphology``

  - Created ``photutils.morphology`` subpackage. [#428]

  - Removed ``marginalize_data2d`` function. [#428]

  - Moved ``cutout_footprint`` from ``photutils.morphology`` to
    ``photutils.utils``. [#428]

  - Added a function to calculate the Gini coefficient (``gini``).
    [#343]

- ``photutils.psf``

  - Removed the ``effective_gain`` keyword from ``psf_photometry``.
    Users must now input the total error, which can be calculated
    using the ``calc_total_error`` function. [#368]

- ``photutils.segmentation``

  - Removed the ``effective_gain`` keyword from ``SourceProperties``
    and ``source_properties``.  Users must now input the total error,
    which can be calculated using the ``calc_total_error`` function.
    [#368]

- ``photutils.utils``

  - Renamed ``calculate_total_error`` to ``calc_total_error``. [#368]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed a bug in ``aperture_photometry`` so that single-row output
    tables do not return a multidimensional column. [#446]

- ``photutils.centroids``

  - Fixed a bug in ``centroid_1dg`` and ``centroid_2dg`` that occurred
    when the input data contained invalid (NaN or inf) values. [#428]

- ``photutils.segmentation``

  - Fixed a bug in ``SourceProperties`` where ``error`` and
    ``background`` units were sometimes dropped. [#441]


0.2.2 (2016-07-06)
------------------

General
^^^^^^^

- Dropped numpy 1.6 support. Minimal required version is now numpy
  1.7. [#327]

- Fixed configparser for Python 3.5. [#366, #384]

Bug Fixes
^^^^^^^^^

- ``photutils.detection``

  - Fixed an issue to update segmentation image slices after
    deblending. [#340]

  - Fixed source deblending to pass the pixel connectivity to the
    watershed algorithm. [#347]

  - SegmentationImage properties are now cached instead of recalculated,
    which significantly improves performance. [#361]

- ``photutils.utils``

  - Fixed a bug in ``pixel_to_icrs_coords`` where the incorrect pixel
    origin was being passed. [#348]


0.2.1 (2016-01-15)
------------------

Bug Fixes
^^^^^^^^^

- ``photutils.background``

  - Added more robust version checking of Astropy. [#318]

- ``photutils.detection``

  - Added more robust version checking of Astropy. [#318]

- ``photutils.segmentation``

  - Fixed issue where ``SegmentationImage`` slices were not being updated.
    [#317]

  - Added more robust version checking of scikit-image. [#318]


0.2 (2015-12-31)
----------------

General
^^^^^^^

- Photutils has the following requirements:

  - Python 2.7 or 3.3 or later

  - Numpy 1.6 or later

  - Astropy v1.0 or later

New Features
^^^^^^^^^^^^

- ``photutils.detection``

  - ``find_peaks`` now returns an Astropy Table containing the (x, y)
    positions and peak values. [#240]

  - ``find_peaks`` has new ``mask``, ``error``, ``wcs`` and ``subpixel``
    precision options. [#244]

  - ``detect_sources`` will now issue a warning if the filter kernel
    is not normalized to 1. [#298]

  - Added new ``deblend_sources`` function, an experimental source
    deblender. [#314]

- ``photutils.morphology``

  - Added new ``GaussianConst2D`` (2D Gaussian plus a constant) model.
    [#244]

  - Added new ``marginalize_data2d`` function. [#244]

  - Added new ``cutout_footprint`` function. [#244]

- ``photutils.segmentation``

  - Added new ``SegmentationImage`` class. [#306]

  - Added new ``check_label``, ``keep_labels``, and ``outline_segments``
    methods for modifying ``SegmentationImage``. [#306]

- ``photutils.utils``

  - Added new ``random_cmap`` function to generate a colormap comprised
    of random colors. [#299]

  - Added new ``ShepardIDWInterpolator`` class to perform Inverse
    Distance Weighted (IDW) interpolation. [#307]

  - The ``interpolate_masked_data`` function can now interpolate
    higher-dimensional data. [#310]

API Changes
^^^^^^^^^^^

- ``photutils.segmentation``

  - The ``relabel_sequential``, ``relabel_segments``,
    ``remove_segments``, ``remove_border_segments``, and
    ``remove_masked_segments`` functions are now ``SegmentationImage``
    methods (with slightly different names). [#306]

  - The ``SegmentProperties`` class has been renamed to
    ``SourceProperties``.  Likewise, the ``segment_properties``
    function has been renamed to ``source_properties``. [#306]

  - The ``segment_sum`` and ``segment_sum_err`` attributes have been
    renamed to ``source_sum`` and ``source_sum_err``, respectively. [#306]

  - The ``background_atcentroid`` attribute has been renamed to
    ``background_at_centroid``. [#306]

Bug Fixes
^^^^^^^^^

- ``photutils.aperture``

  - Fixed an issue where ``np.nan`` or ``np.inf`` were not properly
    masked. [#267]

- ``photutils.geometry``

  - ``overlap_area_triangle_unit_circle`` handles correctly a corner case
    in some i386 systems where the area of the aperture was not computed
    correctly. [#242]

  - ``rectangular_overlap_grid`` and ``elliptical_overlap_grid`` fixes to
    normalization of subsampled pixels. [#265]

  - ``overlap_area_triangle_unit_circle`` handles correctly the case where
    a line segment intersects at a triangle vertex. [#277]

Other Changes and Additions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Updated astropy-helpers to v1.1. [#302]


0.1 (2014-12-22)
----------------

- Photutils 0.1 was released on December 22, 2014. It requires Astropy
  version 0.4 or later.
