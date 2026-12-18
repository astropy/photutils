.. _psf-photometry:

PSF Photometry (`photutils.psf`)
================================

The `photutils.psf` subpackage contains tools for model-fitting
photometry, often called "PSF photometry".


PSF Photometry Overview
-----------------------

Photutils provides a modular set of tools to perform PSF photometry
for different science cases. The tools are implemented as classes that
perform various subtasks of PSF photometry. High-level classes are also
provided to connect these pieces together.

The two main PSF-photometry classes are `~photutils.psf.PSFPhotometry`
and `~photutils.psf.IterativePSFPhotometry`.
`~photutils.psf.PSFPhotometry` provides the framework for a flexible PSF
photometry workflow that can find sources in an image, optionally group
overlapping sources, fit the PSF model to the sources, and subtract the
fit PSF models from the image.

`~photutils.psf.IterativePSFPhotometry` is an iterative version of
`~photutils.psf.PSFPhotometry` where new sources are detected in the
residual image after the fit sources are subtracted. The iterative
process can be useful for crowded fields where sources are blended. A
``mode`` keyword is provided to control the behavior of the iterative
process, where either all sources or only the newly detected sources are
fit in subsequent iterations. The process repeats until no additional
sources are detected or a maximum number of iterations has been
reached. When used with the `~photutils.detection.DAOStarFinder`,
`~photutils.psf.IterativePSFPhotometry` is essentially an implementation
of the DAOPHOT algorithm described by Stetson in his `seminal paper
<https://ui.adsabs.harvard.edu/abs/1987PASP...99..191S/abstract>`_ for
crowded-field stellar photometry.

The source-finding step is controlled by the ``finder``
keyword, where one inputs a callable function or class
instance. Typically, this would be one of the source-detection
classes implemented in the `photutils.detection`
subpackage, e.g., `~photutils.detection.DAOStarFinder`,
`~photutils.detection.IRAFStarFinder`, or
`~photutils.detection.StarFinder`.

After finding sources, one can optionally apply a clustering algorithm
to group overlapping sources using the ``grouper`` keyword. Usually,
groups are formed by a distance criterion, which is the case for the
grouping algorithm proposed by Stetson. Sources that are grouped are
fit simultaneously. The reason behind the construction of groups and
not fitting all sources simultaneously is illustrated as follows:
imagine that one would like to fit 300 sources and the model for each
source has three parameters to be fitted. If one constructs a single
model to fit the 300 sources simultaneously, then the optimization
algorithm will have to search for the solution in a 900-dimensional
space, which is computationally expensive and error-prone. Having
smaller groups of sources effectively reduces the dimension of the
parameter space, which facilitates the optimization process. For more
details see :ref:`source-grouping`.

The local background around each source can optionally be subtracted
using the ``local_bkg_estimator`` keyword. This keyword accepts a
`~photutils.background.LocalBackground` instance that estimates the
local statistics in a circular annulus aperture centered on each source.
The size of the annulus and the statistic function can be configured in
`~photutils.background.LocalBackground`.

The next step is to fit the sources and/or groups. This
task is performed using an Astropy fitter, for example
`~astropy.modeling.fitting.TRFLSQFitter`, input via the ``fitter``
keyword. All of the PSF models provided by `photutils.psf`, both the
analytic and the image-based models, provide analytic Jacobians that the
fitters use automatically, avoiding finite-difference approximations
of the parameter derivatives and speeding up the fits. The shape of
the region to be fitted can be configured using the ``fit_shape``
parameter. In general, ``fit_shape`` should be set to a small size
(e.g., (5, 5)) that covers the central part of the source with the
highest flux signal-to-noise. The initial positions are derived from
the ``finder`` algorithm. The initial flux values for the fit are
derived from measuring the flux in a circular aperture with radius
``aperture_radius``. Alternatively, the initial positions and fluxes can
be input in a table via the ``init_params`` keyword when calling the
class.

After sources are fitted, a model image of the fit
sources or a residual image can be generated using the
:meth:`~photutils.psf.PSFPhotometry.make_model_image` and
:meth:`~photutils.psf.PSFPhotometry.make_residual_image` methods,
respectively.

For `~photutils.psf.IterativePSFPhotometry`, the above steps can be
repeated until no additional sources are detected (or until a maximum
number of iterations is reached).

The `~photutils.psf.PSFPhotometry` and
`~photutils.psf.IterativePSFPhotometry` classes provide the structure
in which the PSF-fitting steps described above are performed, but
all the stages can be turned on or off or replaced with different
implementations as the user desires. This makes the tools very flexible.
One can also bypass several of the steps by directly inputting to
``init_params`` an Astropy table containing the initial parameters for
the source centers, fluxes, group identifiers, and local backgrounds.
This is also useful if one is interested in fitting only one or a few
sources in an image.


.. _psf-terminology:

Terminology
-----------

PSF photometry measures the flux and position of a star by fitting a
model of how the light of a point source is distributed over the pixels
of an image. Several closely related terms are used for such models,
including "PSF", "PRF", and "ePSF", and different astronomy subfields
use them in slightly different ways. This section defines the terms as
they are used in `photutils.psf`.

Point Spread Function (PSF)
    The PSF is the distribution of light from a point source at the
    detector, after the light has passed through the atmosphere (for
    ground-based data) and the telescope optics. It is a smooth,
    continuous function of position that does not depend on the detector
    pixels. It is sometimes called the instrumental PSF (iPSF) to make
    that explicit.

Pixel response function
    A detector does not record the PSF itself. Each pixel collects the
    light that falls on its area and reports a single value. The pixel
    response function describes how sensitive a pixel is to light at
    each position within it. The simplest and most common assumption is
    that a pixel is equally sensitive over its whole area. Some authors
    abbreviate the pixel response function as "PRF". We always write it
    out in full, because we use "PRF" for the Point Response Function
    defined next.

Effective PSF (ePSF) or Point Response Function (PRF)
    The ePSF is the PSF as it is recorded by the pixels. Formally, it
    is the convolution of the PSF and the pixel response function.
    Its value at a given offset from a source is the fraction of the
    source flux that is recorded by a pixel centered at that offset.
    For pixels with a uniform response, that is the integral of the PSF
    over the area of the pixel. "ePSF" and "PRF" are two names for the
    same function. The name "ePSF" comes from `Anderson & King 2000
    <https://ui.adsabs.harvard.edu/abs/2000PASP..112.1360A/abstract>`_,
    which describes this formalism in detail. The name "PRF" emphasizes
    that the function describes the response of the detector to a point
    source, rather than the PSF of the optics.

The pixel values of an image are samples of the ePSF, not of the PSF.
Like the PSF, the ePSF is a continuous function, because a pixel could
be centered at any offset from a source. The image of a star samples
the ePSF at a spacing of one pixel, at offsets that depend on where the
center of the star falls within a pixel. An oversampled ePSF samples the
same function on a finer grid. Each of its values is still the flux in a
whole detector pixel, not the flux in a subpixel.

A model that is fit to the pixel values of an image should therefore
represent the ePSF. The names of the models in `photutils.psf` show what
each model represents:

- The analytic models whose names end in ``PSF`` (e.g.,
  `~photutils.psf.CircularGaussianPSF`) give the value of the PSF at the
  input positions. They are not integrated over the pixels.

- The analytic models whose names end in ``PRF`` (e.g.,
  `~photutils.psf.CircularGaussianPRF`) are integrated over the pixels,
  assuming that the response is uniform across a pixel.

- The image-based models (`~photutils.psf.ImagePSF` and
  `~photutils.psf.GriddedPSFModel`) interpolate an input image and do
  not integrate it over the pixels. Despite the "PSF" in their names,
  their input images must be ePSFs. An ePSF that is built from observed
  stars (see :ref:`build-epsf`) includes the actual response of the
  pixels.

The difference between the PSF and the ePSF is largest for undersampled
data, where the PSF is narrow compared with a pixel, and for detectors
with significant sensitivity variations within a pixel. For such data,
the PSF is much sharper than the image of a star, and the sum of its
values at the pixel centers changes with the subpixel position of the
star. The difference is smaller for well-sampled data, but it does
not vanish, because the integration over a pixel always broadens the
profile. A PSF model with a known, fixed width is then narrower than
the image of a star, which biases the fitted flux. The distinction
is largely inconsequential when the model width is measured directly
from the pixelated image of a well-sampled star, as the measured width
already incorporates the effects of broadening.

In common usage, all of these functions are often simply called
the "PSF", and "PSF photometry" refers to the general technique of
model-fitting photometry, regardless of exactly which kind of model is
fit. We use both terms in that broad sense throughout `photutils.psf`
and this documentation, and we use the specific terms defined above
where the distinction matters.


.. _psf-models:

PSF Models
----------

As mentioned above, PSF photometry fundamentally involves fitting
models to data. As such, the PSF model is a critical component of PSF
photometry. For accurate results, both for photometry and astrometry,
the PSF model should be a good representation of the actual data. The
PSF model can be a simple analytic function, such as a 2D Gaussian
or Moffat profile, or it can be a more complex model derived from a
2D PSF image, e.g., an effective PSF (ePSF). The PSF model can also
encapsulate changes in the PSF across the detector, e.g., due to optical
aberrations.

For image-based PSF models, the PSF model is typically derived from
observed data or from detailed optical modeling. The PSF model can be
a single PSF model for the entire image or a grid of PSF models at
fiducial detector positions. Image-based PSF models are also often
oversampled with respect to the pixel grid to increase the accuracy of
fitting the PSF model.

The observatory that obtained the data may provide tools for creating
PSF models for their data or an empirical library of PSF models
based on previous observations. For example, the `Hubble Space
Telescope <https://www.stsci.edu/hst>`_ provides libraries of
empirical PSF models for ACS and WFC3 (e.g., `WFC3 PSF Search
<https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/psf/psf-search>`_).
Similarly, the `James Webb Space Telescope <https://www.stsci.edu/jwst>`_
and the `Nancy Grace Roman Space Telescope <https://www.stsci.edu/roman>`_
provide the `STPSF <https://stpsf.readthedocs.io/>`_ Python software
for creating PSF models. In particular, STPSF outputs gridded PSF
models directly as Photutils `~photutils.psf.GriddedPSFModel` instances.

If you cannot obtain a PSF model from an empirical library or
observatory-provided tool, Photutils provides tools for creating an
empirical PSF model from the data itself, provided you have a large
number of isolated stars. Please see :ref:`build-epsf` for more
information and an example.

The `photutils.psf` subpackage provides several PSF models that
can be used for PSF photometry. The PSF models are based on the
:ref:`Astropy models and fitting <astropy:astropy-modeling>` framework.
The PSF models are used as input (via the ``psf_model`` parameter)
to the PSF photometry classes `~photutils.psf.PSFPhotometry` and
`~photutils.psf.IterativePSFPhotometry`. The PSF models are fitted to
the data using an Astropy fitter class. Typically, the model position
(``x_0`` and ``y_0``) and flux (``flux``) parameters are varied
during the fitting process. The PSF model can also include additional
parameters, such as the full width at half maximum (FWHM) or sigma of
a Gaussian PSF or the alpha and beta parameters of a Moffat PSF. By
default, these additional parameters are "fixed" (i.e., not varied
during the fitting process). The user can choose to also vary these
parameters by setting the ``fixed`` attribute on the model parameter
to `False`. The position and/or flux parameters can also be fixed
during the fitting process if needed, e.g., for forced photometry (see
:ref:`psf-forced-photometry`). Any of the model parameters can also be
bounded during the fitting process (see :ref:`psf-bounded-parameters`).

You can also create your own custom PSF model using the Astropy modeling
framework. The PSF model must be a 2D model that is a subclass of
`~astropy.modeling.Fittable2DModel`. It must have parameters called
``x_0``, ``y_0``, and ``flux``, specifying the central position and
total integrated flux. The value of the model at a position should be
the flux in a detector pixel centered at that position (see
:ref:`psf-terminology`), especially for data that are undersampled.


Analytic PSF Models
^^^^^^^^^^^^^^^^^^^

The `photutils.psf` subpackage provides the following analytic PSF
models:

- `~photutils.psf.GaussianPSF`: a general 2D Gaussian PSF model
  parameterized in terms of the position, total flux, and full width
  at half maximum (FWHM) along the x- and y-axes. Rotation can also be
  included.

- `~photutils.psf.CircularGaussianPSF`: a circular 2D Gaussian PSF model
  parameterized in terms of the position, total flux, and FWHM.

- `~photutils.psf.GaussianPRF`: a general 2D Gaussian PRF model
  parameterized in terms of the position, total flux, and FWHM
  along the x- and y-axes. Rotation can also be included.

- `~photutils.psf.CircularGaussianPRF`: a circular 2D Gaussian PRF model
  parameterized in terms of the position, total flux, and FWHM.

- `~photutils.psf.CircularGaussianSigmaPRF`: a circular 2D Gaussian PRF
  model parameterized in terms of the position, total flux, and sigma
  (standard deviation).

- `~photutils.psf.MoffatPSF`: a 2D Moffat PSF model parameterized in
  terms of the position, total flux, :math:`\alpha`, and :math:`\beta`
  parameters.

- `~photutils.psf.MoffatPRF`: a 2D Moffat PRF model with the same
  parameters as `~photutils.psf.MoffatPSF`.

- `~photutils.psf.AiryDiskPSF`: a 2D Airy disk PSF model parameterized
  in terms of the position, total flux, and radius of the first dark
  ring.

- `~photutils.psf.AiryDiskPRF`: a 2D Airy disk PRF model with the same
  parameters as `~photutils.psf.AiryDiskPSF`.

Note there are two types of defined models, PSF and PRF models. The PSF
models are evaluated by sampling the analytic function at the input (x,
y) coordinates. The PRF models are evaluated by integrating the analytic
function over the pixel areas.

The values of a PSF model on a grid of detector pixels are the values
of the PSF at the pixel centers, not the fluxes in the pixels. For a
PSF that is undersampled by the detector pixels (a FWHM of less than
about 2 pixels), a PSF model is sharper than the sources in the data
and the sum of its values over the pixels depends on the subpixel
position of the source. Even for a well-sampled PSF, a PSF model whose
shape parameters are fixed gives fitted fluxes that are biased by a few
percent for a FWHM of 2 to 3 pixels, because the integration over a
pixel broadens the image of a source. The PRF models should therefore
be used to fit the pixel values of an image, e.g., for PSF photometry.
Every PSF model above has a PRF counterpart.

The Gaussian PRF models are integrated over the pixels analytically.
The Moffat and Airy disk PRF models are integrated numerically at
``n_nodes**2`` points in each pixel (81 by default), so they are much
slower to evaluate than their PSF counterparts. On a 7 x 7 pixel cutout,
which is typical for PSF fitting, `~photutils.psf.MoffatPRF` takes about
0.05 ms to evaluate and `~photutils.psf.AiryDiskPRF` about 0.08 ms,
which is about 10 times slower than `~photutils.psf.MoffatPSF` (0.005
ms) and `~photutils.psf.AiryDiskPSF` (0.009 ms). On a 101 x 101 pixel
image they take about 7 ms and 13 ms, which is about 70 times slower
than the PSF models (0.1 ms and 0.2 ms). A smaller ``n_nodes`` reduces
the time at the cost of accuracy.

If one needs a custom PRF model based on an analytical PSF
model that has no PRF counterpart, evaluate the PSF model on
an oversampled grid (a Moffat profile is used below only as an
illustration) and integrate the result over the detector pixels
with `~photutils.psf.make_epsf_from_psf`. The resulting image
can then be used as the input to `~photutils.psf.ImagePSF` (see
:ref:`psf-image-models` below) with the same oversampling factor to
create an image-based PSF model::

    >>> import numpy as np
    >>> from photutils.psf import ImagePSF, MoffatPSF, make_epsf_from_psf
    >>> oversampling = 4
    >>> yy, xx = np.mgrid[-50:51, -50:51] / oversampling
    >>> psf = MoffatPSF(alpha=1.2, beta=2.5)(xx, yy)
    >>> epsf = make_epsf_from_psf(psf, oversampling=oversampling)
    >>> model = ImagePSF(epsf, oversampling=oversampling)

The values of the oversampled PSF model sum to the square of the
oversampling factor, apart from the flux outside of the grid, which is
the normalization that `~photutils.psf.ImagePSF` requires. Discretizing
the model on the detector pixel grid with
:func:`~astropy.convolution.discretize_model` (with
``mode='oversample'`` or ``mode='integrate'``) also gives a
pixel-integrated image, but only for one subpixel position of the
source. A model made from that image is not accurate at other
positions unless the PSF is well sampled.

Note that all of the analytic models above have additional shape
parameters beyond the standard PSF model parameters of position and
flux (``x_0``, ``y_0``, and ``flux``), which are fixed by default as
described above.

.. _psf-custom-models:

Custom PSF Models
^^^^^^^^^^^^^^^^^

It is recommended that one use the PSF models provided by
`photutils.psf` because they are optimized for PSF photometry. If a
different PSF profile is needed, there are two ways to make a model for
it.

If the shape of the PSF is known and does not need to be fit, evaluate
the profile on an oversampled grid and use the result to make an
image-based model with :func:`~photutils.psf.make_epsf_from_psf` and
`~photutils.psf.ImagePSF`, as shown above for the Moffat profile. This
is the recommended approach because the resulting model is integrated
over the detector pixels.

If the shape parameters of the PSF need to be fit, define a model with
the Astropy modeling framework. The PSF photometry classes accept any
`~astropy.modeling.Fittable2DModel` that has parameters named ``x_0``,
``y_0``, and ``flux``. The model must be normalized so that ``flux`` is
the total flux of the source for any values of the shape parameters. For
example, a PSF model that is the sum of two circular Gaussians with the
same center::

    >>> import numpy as np
    >>> from astropy.modeling import Fittable2DModel, Parameter
    >>> class DoubleGaussianPSF(Fittable2DModel):
    ...     flux = Parameter(default=1.0)
    ...     x_0 = Parameter(default=0.0)
    ...     y_0 = Parameter(default=0.0)
    ...     sigma_core = Parameter(default=1.0, fixed=True)
    ...     sigma_wing = Parameter(default=3.0, fixed=True)
    ...     wing_ratio = Parameter(default=0.1, fixed=True)
    ...
    ...     @staticmethod
    ...     def evaluate(x, y, flux, x_0, y_0, sigma_core, sigma_wing,
    ...                  wing_ratio):
    ...         r2 = (x - x_0)**2 + (y - y_0)**2
    ...         core = np.exp(-0.5 * r2 / sigma_core**2)
    ...         wing = wing_ratio * np.exp(-0.5 * r2 / sigma_wing**2)
    ...         norm = 2.0 * np.pi * (sigma_core**2
    ...                               + wing_ratio * sigma_wing**2)
    ...         return flux * (core + wing) / norm

    >>> model = DoubleGaussianPSF(sigma_core=1.2, sigma_wing=3.5)

This model is evaluated at the input positions and is not integrated
over the detector pixels, so it has the same limitations as the ``*PSF``
models described above. It is sharper than the sources in the data,
and its fitted fluxes are biased unless the PSF is well sampled by the
detector pixels. For accurate photometry, the ``evaluate`` method should
instead return the profile integrated over each pixel, as the ``*PRF``
models provided by `photutils.psf` do.

A model whose position and flux parameters have other names can also be
used if it has ``x_name``, ``y_name``, and ``flux_name`` attributes that
contain the names of those parameters.

The :func:`~photutils.psf.make_psf_model` function, which wraps an
Astropy fittable 2D model in a compound model, is deprecated and will be
removed in version 4.0. Use one of the two approaches above instead.


.. _psf-image-models:

Image-based PSF Models
^^^^^^^^^^^^^^^^^^^^^^

Image-based PSF models are typically derived from observed data or from
detailed optical modeling. The PSF model can be a single PSF model for
the entire image or a grid of PSF models at fiducial detector positions,
which are then interpolated for specific locations.

The model classes below provide the tools needed to perform PSF
photometry within Photutils using the Astropy modeling and fitting
framework. The user must provide the image-based PSF model as an input
to these classes. The input image(s) can be oversampled to increase the
accuracy of the PSF model.

- `~photutils.psf.ImagePSF`: a general class for image-based PSF models
  that allows for intensity scaling and translations.

- `~photutils.psf.GriddedPSFModel`: a PSF model that contains a grid of
  image-based ePSF models at fiducial detector positions.

These models interpolate the input image(s) and do not integrate them
over the detector pixels. The input must therefore be an effective
PSF (ePSF), in which each value is the fraction of the source flux
that falls in a whole detector pixel centered at that position
relative to the source. An oversampled PSF whose values are samples
of the PSF, such as the output of an optical model, is not an ePSF.
A model made from such an image is sharper than the sources in the
data. If the PSF is also undersampled by the detector pixels, the sum
of the model over the detector pixels changes with the subpixel
position of the source. Use `~photutils.psf.make_epsf_from_psf` to
make an ePSF from a sampled PSF::

    >>> from photutils.psf import ImagePSF, make_epsf_from_psf
    >>> epsf = make_epsf_from_psf(psf, oversampling=4)  # doctest: +SKIP
    >>> model = ImagePSF(epsf, oversampling=4)  # doctest: +SKIP

An optical model with an even oversampling factor typically returns
an image with an even number of points along each axis, with the PSF
centered between the four central grid points. The image-based models
accept such an image, and the ePSF made from it, as they are. If an
ePSF with the PSF center on a grid point is needed, for example to
compare it with an ePSF made by `~photutils.psf.EPSFBuilder`, use the
``midpoints=True`` option of `~photutils.psf.make_epsf_from_psf`. It
makes the ePSF at the points midway between the input grid points, so
the output image has one fewer point along each axis.

The gridded ePSF models that `STPSF <https://stpsf.readthedocs.io/>`_
makes with its ``psf_grid`` method (see
`~photutils.psf.webbpsf_reader`) are already integrated over the
detector pixels, so `~photutils.psf.make_epsf_from_psf` must not be
applied to them. STPSF integrates the sampled PSF with a discrete box
kernel, however, which is a low-order approximation of the integral.
In tests with STPSF 2.2.0 and an oversampling factor of 4, the ePSF
peak was too low by 2.5%, 1.1%, and 0.9% for the JWST NIRCam F115W,
F200W, and F444W filters, and the fluxes fitted with these models
to stars made from an accurate ePSF were too high by 1.3%, 0.6%,
and 0.5%. With an oversampling factor of 5 the errors were about a
third as large and had the opposite sign. When that accuracy matters,
make the ePSF from the oversampled PSF that the STPSF ``calc_psf``
method returns, which is sampled at the grid points::

    import stpsf
    from photutils.psf import ImagePSF, make_epsf_from_psf

    nrc = stpsf.NIRCam()
    nrc.filter = 'F115W'
    oversampling = 4
    hdulist = nrc.calc_psf(fov_pixels=101, oversample=oversampling)
    psf = hdulist['OVERDIST'].data * oversampling**2
    epsf = make_epsf_from_psf(psf, oversampling=oversampling)
    model = ImagePSF(epsf, oversampling=oversampling)

The values that ``calc_psf`` returns sum to the fraction of the flux
that is inside the field of view, so multiplying them by the square
of the oversampling factor gives the normalization that
`~photutils.psf.ImagePSF` requires.

An image-based model is zero outside of its input image, so the flux
of the PSF wings beyond the image is not in the model. The sum of
the model over the detector pixels is then smaller than the model
flux, and it changes with the subpixel position of the source because
the number of detector pixels inside the image changes. For a
simulated JWST NIRCam F115W ePSF, the sum changes by up to 2.5% for
an image that covers 6x6 detector pixels and by up to 0.6% for one
that covers 16x16 pixels. The ePSF image should therefore be large
enough that the ePSF is small at its edges. The fluxes and positions
fitted by the PSF photometry classes are not affected if the fitted
region of each source is well inside the image, but the model and
residual images do not include the flux outside of it.


.. _psf-gridded-cutout:

Gridded PSF Models on Image Cutouts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A `~photutils.psf.GriddedPSFModel` interpolates its grid of ePSFs at
the position of each source. The pixel coordinates of the image must
therefore be the detector coordinates in which the grid positions
(``grid_xypos``) are defined. That is not the case for a cutout of an
image or for a detector subarray, whose pixel coordinates are offset
from the detector coordinates. The model then interpolates the grid at
the wrong detector position, and the fitted fluxes and positions can be
wrong.

To fit the sources in a cutout, make a model for the cutout with the
:meth:`~photutils.psf.GriddedPSFModel.make_cutout_model` method.
Its input is the ``(x, y)`` position of the ``(0, 0)`` pixel of the
cutout in the detector coordinates of the grid. For a full-frame
image ``data``, a gridded PSF model ``psf_model``, and a star finder
``finder``:

.. doctest-skip::

    >>> from photutils.psf import PSFPhotometry
    >>> xstart, ystart = 800, 500
    >>> cutout = data[ystart:ystart + 200, xstart:xstart + 200]
    >>> cutout_model = psf_model.make_cutout_model((xstart, ystart))
    >>> psfphot = PSFPhotometry(cutout_model, (5, 5), finder=finder,
    ...                         aperture_radius=4)
    >>> phot = psfphot(cutout)

The cutout model shares the ePSF grid data with the input model, so the
data are not copied. The fitted positions in the output table are in
the pixel coordinates of the cutout. Add the origin to them to get the
positions in the full image.

For a `~photutils.utils.CutoutImage` object, the origin is
its ``xyorigin`` attribute, for any cutout mode. For an
`~astropy.nddata.Cutout2D` object, the origin is its ``origin_original``
attribute minus its ``origin_cutout`` attribute. The ``origin_cutout``
attribute is nonzero only for a cutout made with ``mode='partial'`` that
extends beyond the lower or left edge of the image.


.. _psf-photometry-examples:

PSF Photometry Examples
-----------------------

Let's start with a simple example using simulated stars whose PSF is
assumed to be Gaussian. We'll create a synthetic image using tools
provided by the `photutils.psf` and
:ref:`photutils.simulation <simulation>` modules::

    >>> import numpy as np
    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import (Uniform, make_gaussian_noise,
    ...                                   make_random_image)
    >>> psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    >>> psf_shape = (9, 9)
    >>> n_sources = 10
    >>> shape = (101, 101)
    >>> data, true_params = make_random_image(
    ...     shape, psf_model, n_sources,
    ...     params={'flux': Uniform(500, 700)},
    ...     model_shape=psf_shape, min_separation=10, rng=0)
    >>> noise = make_gaussian_noise(data.shape, mean=0, sigma=1, rng=0)
    >>> data += noise
    >>> error = np.full(data.shape, 1.0)

Let's plot the image:

.. plot::

    import matplotlib.pyplot as plt
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import (Uniform, make_gaussian_noise,
                                      make_random_image)

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_shape = (9, 9)
    n_sources = 10
    shape = (101, 101)
    data, true_params = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(500, 700)}, model_shape=psf_shape,
        min_separation=10, rng=0)
    noise = make_gaussian_noise(data.shape, mean=0, sigma=1, rng=0)
    data += noise

    fig, ax = plt.subplots()
    axim = ax.imshow(data, origin='lower')
    ax.set_title('Simulated Data')
    fig.colorbar(axim)


Fitting Multiple Sources
^^^^^^^^^^^^^^^^^^^^^^^^

Now let's use `~photutils.psf.PSFPhotometry` to perform PSF photometry
on the sources in this image. Note that the input image must be
background-subtracted prior to using the photometry classes. See
:ref:`background` for tools to subtract a global background from an
image. This step is not needed for our synthetic image because it does
not include background.

We'll use the `~photutils.detection.DAOStarFinder` class for
source detection. We'll estimate the initial fluxes of each
source using a circular aperture with a radius of 4 pixels. The
central 5x5 pixel region of each source will be fit using a
`~photutils.psf.CircularGaussianPRF` PSF model. First, let's create an
instance of the `~photutils.psf.PSFPhotometry` class::

    >>> from photutils.detection import DAOStarFinder
    >>> from photutils.psf import PSFPhotometry
    >>> psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    >>> fit_shape = (5, 5)
    >>> finder = DAOStarFinder(6.0, 2.0)
    >>> psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
    ...                         aperture_radius=4)

To perform the PSF fitting, we then call the class instance
on the data array, and optionally an error and mask array. A
`~astropy.nddata.NDData` object holding the data, error, and mask arrays
can also be input into the ``data`` parameter. Note that all nonfinite
(e.g., NaN or inf) data values are automatically masked. Here we input
the data and error arrays::

    >>> phot = psfphot(data, error=error)

A table of initial PSF model parameter values can also be input when
calling the class instance. An example of that is shown later.

Equivalently, one can input an `~astropy.nddata.NDData` object with any
uncertainty object that can be converted to standard-deviation errors:

.. doctest-skip::

    >>> from astropy.nddata import NDData, StdDevUncertainty
    >>> uncertainty = StdDevUncertainty(error)
    >>> nddata = NDData(data, uncertainty=uncertainty)
    >>> phot2 = psfphot(nddata)

The result is an Astropy `~astropy.table.QTable` with columns for the
source and group identification numbers, the x, y, and flux initial,
fit, and error values, local background, number of unmasked pixels
fit, the group size, quality-of-fit metrics, flags, and the covariance
of the fit x and y positions. See the
`~photutils.psf.PSFPhotometry` documentation for descriptions of the
output columns.

The full table cannot be shown here as it has many columns, but let's
print the source ID along with the fit x, y, and flux values::

    >>> phot['x_fit'].info.format = '.4f'  # optional format
    >>> phot['y_fit'].info.format = '.4f'
    >>> phot['flux_fit'].info.format = '.4f'
    >>> print(phot[('id', 'x_fit', 'y_fit', 'flux_fit')])
     id  x_fit   y_fit  flux_fit
    --- ------- ------- --------
      1 54.0724  7.2504 513.1636
      2 28.5810 25.1126 534.1069
      3 79.1456 28.2577 619.1487
      4 62.7382 48.1155 562.4948
      5 88.3744 53.6378 615.2590
      6 79.3646 60.6266 652.4759
      7 90.4410 71.5830 598.4498
      8  7.3078 78.0690 639.2781
      9  5.0284 89.3698 546.8514
     10 71.3389 90.0853 694.5562

If a celestial WCS is input with the ``wcs`` keyword (or as the
``wcs`` attribute of an `~astropy.nddata.NDData` input), the table
also includes the sky position of each fit source center
(``sky_position``) and its errors in arcsec along the longitude and
latitude directions of the celestial frame of the WCS (e.g., Right
Ascension and Declination for an equatorial frame). The sky errors
account for the covariance of the fit x and y positions (the
``position_err_covariance_xy`` column). The covariance of the two
sky errors is in the ``sky_position_err_covariance_lon_lat``
column::

    >>> from photutils.simulation import make_wcs
    >>> wcs = make_wcs(data.shape)
    >>> phot = psfphot(data, error=error, wcs=wcs)
    >>> phot['sky_position_lon_err'].info.format = '.5f'  # optional format
    >>> phot['sky_position_lat_err'].info.format = '.5f'
    >>> colnames = ('id', 'sky_position_lon_err', 'sky_position_lat_err')
    >>> print(phot[colnames][:3])
     id sky_position_lon_err sky_position_lat_err
               arcsec               arcsec
    --- -------------------- --------------------
      1              0.00138              0.00139
      2              0.00134              0.00133
      3              0.00115              0.00115

Let's create the residual image::

    >>> resid = psfphot.make_residual_image(data)

and plot it:

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import simple_norm
    from photutils.detection import DAOStarFinder
    from photutils.psf import CircularGaussianPRF, PSFPhotometry
    from photutils.simulation import (Uniform, make_gaussian_noise,
                                      make_random_image)

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_shape = (9, 9)
    n_sources = 10
    shape = (101, 101)

    data, true_params = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(500, 700)}, model_shape=psf_shape,
        min_separation=10, rng=0)
    noise = make_gaussian_noise(data.shape, mean=0, sigma=1, rng=0)
    data += noise
    error = np.full(data.shape, 1.0)

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, error=error)

    resid = psfphot.make_residual_image(data)

    fig, ax = plt.subplots(ncols=3, figsize=(15, 5))
    norm = simple_norm(data, 'sqrt', percent=99)
    ax[0].imshow(data, norm=norm, origin='lower')
    ax[1].imshow(data - resid, norm=norm, origin='lower')
    im = ax[2].imshow(resid, norm=norm, origin='lower')
    ax[0].set_title('Data')
    ax[1].set_title('Model')
    ax[2].set_title('Residual Image')
    fig.tight_layout()

The residual image looks like noise, indicating good fits to the
sources.

Further details about the PSF fitting can be obtained from attributes on
the `~photutils.psf.PSFPhotometry` instance. For example, the results
from the ``finder`` instance called during PSF fitting can be accessed
using the ``finder_results`` attribute (the ``finder`` returns an
Astropy table)::

    >>> psfphot.finder_results['x_centroid'].info.format = '.4f'  # optional format
    >>> psfphot.finder_results['y_centroid'].info.format = '.4f'
    >>> psfphot.finder_results['sharpness'].info.format = '.4f'
    >>> psfphot.finder_results['peak'].info.format = '.4f'
    >>> psfphot.finder_results['flux'].info.format = '.4f'
    >>> psfphot.finder_results['mag'].info.format = '.4f'
    >>> psfphot.finder_results['daofind_mag'].info.format = '.4f'
    >>> print(psfphot.finder_results)
     id x_centroid y_centroid sharpness ...   peak    flux     mag   daofind_mag
    --- ---------- ---------- --------- ... ------- -------- ------- -----------
      1    54.0640     7.2413    0.6242 ... 58.0953 387.1144 -6.4696     -2.2115
      2    28.5730    25.1109    0.6170 ... 57.2457 398.0803 -6.4999     -2.1572
      3    79.1417    28.2659    0.6073 ... 68.6819 466.2874 -6.6716     -2.4014
      4    62.7420    48.1044    0.5985 ... 61.9936 422.5758 -6.5648     -2.3013
      5    88.3949    53.6178    0.6031 ... 64.3926 448.7481 -6.6300     -2.3071
      6    79.3901    60.6061    0.5802 ... 66.3380 476.4017 -6.6949     -2.3425
      7    90.4896    71.5529    0.5712 ... 58.2958 432.3923 -6.5897     -2.1742
      8     7.2952    78.0671    0.6075 ... 70.5544 481.8367 -6.7072     -2.4231
      9     5.0455    89.3669    0.6158 ... 60.1367 408.2941 -6.5274     -2.2420
     10    71.3454    90.0851    0.5842 ... 74.4853 518.6609 -6.7872     -2.5006


Fitting a Single Source
^^^^^^^^^^^^^^^^^^^^^^^

In some cases, one may want to fit only a single source (or a few
sources) in an image. We can do that by defining a table of the sources
that we want to fit. For this example, let's fit the single source at
``(x, y) = (63, 48)``. We first define a table with this position and
then pass that table into the ``init_params`` keyword when calling the
PSF photometry class on the data::

    >>> from astropy.table import QTable
    >>> init_params = QTable()
    >>> init_params['x'] = [63]
    >>> init_params['y'] = [48]
    >>> phot = psfphot(data, error=error, init_params=init_params)

The PSF photometry class allows for flexible input column names
using a heuristic to identify the x, y, and flux columns. See
`~photutils.psf.PSFPhotometry` for more details.

The output table contains only the fit results for the input source::

    >>> phot['x_fit'].info.format = '.4f'  # optional format
    >>> phot['y_fit'].info.format = '.4f'
    >>> phot['flux_fit'].info.format = '.4f'
    >>> print(phot[('id', 'x_fit', 'y_fit', 'flux_fit')])
     id  x_fit   y_fit  flux_fit
    --- ------- ------- --------
      1 62.7382 48.1155 562.4948

Finally, let's show the residual image. The red circular aperture shows
the location of the source that was fit and subtracted.

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.table import QTable
    from astropy.visualization import simple_norm
    from photutils.aperture import CircularAperture
    from photutils.detection import DAOStarFinder
    from photutils.psf import CircularGaussianPRF, PSFPhotometry
    from photutils.simulation import (Uniform, make_gaussian_noise,
                                      make_random_image)

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_shape = (9, 9)
    n_sources = 10
    shape = (101, 101)

    data, true_params = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(500, 700)}, model_shape=psf_shape,
        min_separation=10, rng=0)
    noise = make_gaussian_noise(data.shape, mean=0, sigma=1, rng=0)
    data += noise
    error = np.full(data.shape, 1.0)

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)

    init_params = QTable()
    init_params['x'] = [63]
    init_params['y'] = [48]
    phot = psfphot(data, error=error, init_params=init_params)

    resid = psfphot.make_residual_image(data)
    xypos = zip(phot['x_fit'], phot['y_fit'], strict=True)
    aper = CircularAperture(xypos, r=4)

    fig, ax = plt.subplots(ncols=3, figsize=(15, 5))
    norm = simple_norm(data, 'sqrt', percent=99)
    ax[0].imshow(data, norm=norm, origin='lower')
    ax[1].imshow(data - resid, norm=norm, origin='lower')
    im = ax[2].imshow(resid, norm=norm, origin='lower')
    ax[0].set_title('Data')
    aper.plot(ax=ax[0], color='red')
    ax[1].set_title('Model')
    aper.plot(ax=ax[1], color='red')
    ax[2].set_title('Residual Image')
    aper.plot(ax=ax[2], color='red')
    fig.tight_layout()


.. _psf-forced-photometry:

Forced Photometry (Fixed Model Parameters)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In general, the three parameters fit for each source are the x and
y positions and the flux. However, the Astropy modeling and fitting
framework allows any of these parameters to be fixed during the fitting.

Let's say you want to fix the (x, y) position for each source. You can
do that by setting the ``fixed`` attribute on the model parameters::

    >>> psf_model2 = CircularGaussianPRF(flux=1, fwhm=2.7)
    >>> psf_model2.x_0.fixed = True
    >>> psf_model2.y_0.fixed = True
    >>> psf_model2.fixed
    {'flux': False, 'x_0': True, 'y_0': True, 'fwhm': True}

Now when the model is fit, the flux will be varied, but the (x, y)
position will be fixed at its initial position for every source. Let's
just fit a single source (defined in ``init_params``)::

    >>> psfphot = PSFPhotometry(psf_model2, fit_shape, finder=finder,
    ...                         aperture_radius=4)
    >>> phot = psfphot(data, error=error, init_params=init_params)

The output table shows that the (x, y) position was unchanged, with the
fit values being identical to the initial values. However, the flux was
fit::

    >>> phot['flux_init'].info.format = '.4f'  # optional format
    >>> phot['flux_fit'].info.format = '.4f'
    >>> print(phot[('id', 'x_init', 'y_init', 'flux_init', 'x_fit',
    ...             'y_fit', 'flux_fit')])
     id x_init y_init flux_init x_fit y_fit flux_fit
    --- ------ ------ --------- ----- ----- --------
      1     63     48  556.4320  63.0  48.0 554.1395


.. _psf-bounded-parameters:

Bounded Model Parameters
^^^^^^^^^^^^^^^^^^^^^^^^

The Astropy modeling and fitting framework also allows for bounding the
parameter values during the fitting process. However, not all Astropy
"Fitter" classes support parameter bounds. Please see `Fitting Models to
Data <https://docs.astropy.org/en/stable/modeling/fitting.html>`_ for
more details.

The model parameter bounds apply to all sources in the image,
thus this mechanism cannot be used to bound the x and y positions
of individual sources. However, the x and y positions can be
bounded for individual sources during the fitting by using the
``xy_bounds`` keyword in `~photutils.psf.PSFPhotometry` and
`~photutils.psf.IterativePSFPhotometry`. This keyword accepts a float
or a 2-tuple of floats in ``(x, y)`` order representing the maximum
distance in pixels that a fitted source can be from its initial (x, y)
position.

For example, you may want to constrain the flux of a source to be
between certain values or ensure that it is a nonnegative value. This
can be done by setting the ``bounds`` attribute on the input PSF model
parameters. Here we constrain the flux to be greater than or equal to
0::

    >>> psf_model3 = CircularGaussianPRF(flux=1, fwhm=2.7)
    >>> psf_model3.flux.bounds = (0, None)
    >>> psf_model3.bounds
    {'flux': (0.0, None), 'x_0': (None, None), 'y_0': (None, None), 'fwhm': (1.1754943508222875e-38, None)}

The model parameter ``bounds`` can also be set using the ``min`` and/or
``max`` attributes. Here we set the minimum flux to be 0::

    >>> psf_model3.flux.min = 0
    >>> psf_model3.bounds
    {'flux': (0.0, None), 'x_0': (None, None), 'y_0': (None, None), 'fwhm': (1.1754943508222875e-38, None)}

For this example, let's constrain the flux value to be between
400 and 600::

    >>> psf_model3 = CircularGaussianPRF(flux=1, fwhm=2.7)
    >>> psf_model3.flux.bounds = (400, 600)
    >>> psf_model3.bounds
    {'flux': (400.0, 600.0), 'x_0': (None, None), 'y_0': (None, None), 'fwhm': (1.1754943508222875e-38, None)}


Source Grouping
^^^^^^^^^^^^^^^

Source grouping is an optional feature. To turn it on, create a
`~photutils.psf.SourceGrouper` instance and input it via the ``grouper``
keyword. Here we'll group sources that are within 20 pixels of each
other::

    >>> from photutils.psf import SourceGrouper
    >>> grouper = SourceGrouper(min_separation=20)
    >>> psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
    ...                         grouper=grouper, aperture_radius=4)
    >>> phot = psfphot(data, error=error)

The ``group_id`` column shows that seven groups were identified. The
sources in each group were simultaneously fit::

    >>> print(phot[('id', 'group_id', 'group_size')])
     id group_id group_size
    --- -------- ----------
      1        1          1
      2        2          1
      3        3          1
      4        4          1
      5        5          3
      6        5          3
      7        5          3
      8        6          2
      9        6          2
     10        7          1

Care should be taken in defining the source groups. Simultaneously
fitting very large source groups is computationally expensive and
error-prone, because the number of fitted parameters grows with the
group size. A warning will be raised if the number of sources in a group
exceeds a threshold defined by the ``group_warning_threshold`` keyword.


Local Background Subtraction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To subtract a local background from each source, define a
`~photutils.background.LocalBackground` instance and input it via
the ``local_bkg_estimator`` keyword. Here we'll use an annulus with
an inner and outer radius of 5 and 10 pixels, respectively, with the
`~photutils.background.MMMBackground` statistic (with its default sigma
clipping)::

    >>> from photutils.background import LocalBackground, MMMBackground
    >>> bkgstat = MMMBackground()
    >>> local_bkg_estimator = LocalBackground(5, 10, bkg_estimator=bkgstat)
    >>> finder = DAOStarFinder(10.0, 2.0)
    >>> psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
    ...                         grouper=grouper, aperture_radius=4,
    ...                         local_bkg_estimator=local_bkg_estimator)
    >>> phot = psfphot(data, error=error)

The local background values are output in the table::

    >>> phot['local_bkg'].info.format = '.4f'  # optional format
    >>> print(phot[('id', 'local_bkg')])
     id local_bkg
    --- ---------
      1   -0.0648
      2    0.1359
      3    0.2364
      4   -0.0607
      5    0.2960
      6   -0.1251
      7   -0.0235
      8   -0.2226
      9    0.1916
     10    0.4467

The local background values can also be input directly using the
``init_params`` keyword.


Iterative PSF Photometry
^^^^^^^^^^^^^^^^^^^^^^^^

Now let's use the `~photutils.psf.IterativePSFPhotometry` class to
iteratively fit the sources in the image. This class is useful for
crowded fields where faint sources are very close to bright sources. The
faint sources may not be detected until after the bright sources are
subtracted.

For this simple example, let's input a table of three sources for the
first fit iteration. Subsequent iterations will use the ``finder`` to
find additional sources::

    >>> from photutils.background import LocalBackground, MMMBackground
    >>> from photutils.psf import IterativePSFPhotometry
    >>> fit_shape = (5, 5)
    >>> finder = DAOStarFinder(10.0, 2.0)
    >>> bkgstat = MMMBackground()
    >>> local_bkg_estimator = LocalBackground(5, 10, bkg_estimator=bkgstat)
    >>> init_params = QTable()
    >>> init_params['x'] = [54, 29, 79]
    >>> init_params['y'] = [7, 25, 28]
    >>> psfphot2 = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
    ...                                   local_bkg_estimator=local_bkg_estimator,
    ...                                   aperture_radius=4)
    >>> phot = psfphot2(data, error=error, init_params=init_params)

The table output from `~photutils.psf.IterativePSFPhotometry` contains a
column called ``iter_detected`` that returns the fit iteration in which
the source was detected::

    >>> phot['x_fit'].info.format = '.4f'  # optional format
    >>> phot['y_fit'].info.format = '.4f'
    >>> phot['flux_fit'].info.format = '.4f'
    >>> print(phot[('id', 'iter_detected', 'x_fit', 'y_fit', 'flux_fit')])
     id iter_detected  x_fit   y_fit  flux_fit
    --- ------------- ------- ------- --------
      1             1 54.0723  7.2503 513.9375
      2             1 28.5803 25.1128 531.2012
      3             1 79.1459 28.2581 616.1533
      4             2 62.7384 48.1154 563.4983
      5             2 88.3754 53.6368 610.4133
      6             2 79.3642 60.6269 654.5244
      7             2 90.4409 71.5831 598.8322
      8             2  7.3072 78.0689 642.9561
      9             2  5.0284 89.3705 543.6916
     10             2 71.3401 90.0856 687.1831

The ``mode`` keyword sets which sources are fit in each iteration:

* ``mode='new'`` (the default) fits only the newly detected sources, in
  the residual image. It is faster, and it works well if the sources are
  mostly isolated. It is also the safer choice if the PSF model is not
  accurate.

* ``mode='all'`` fits all of the sources detected so far again, in
  the original image. It requires a ``grouper``. It is slower, but it
  is recommended for accurate photometry of blended sources, e.g., in
  crowded fields. With ``mode='new'``, a source that was fit before its
  neighbor was detected can be assigned some of the neighbor's flux, and
  it is not fit again.

The two modes detect a similar number of sources. Use ``mode='all'``
only with an accurate PSF model. Otherwise, the residuals of bright
sources can be detected as new sources. With ``mode='all'``, these false
detections are fit at the same time as the bright source and can take a
large part of its flux. Check the residual image for residuals around
bright sources.


Estimating the FWHM of Sources
------------------------------

The `photutils.psf` package also provides a convenience
function called `~photutils.psf.fit_fwhm` to estimate the
full width at half maximum (FWHM) of one or more sources in
an image. This function fits the source(s) with a circular
2D Gaussian PRF model (`~photutils.psf.CircularGaussianPRF`)
using the `~photutils.psf.PSFPhotometry` class. If your sources
are noncircular or non-Gaussian, you can fit them with the
`~photutils.psf.PSFPhotometry` class and a different PSF model. Because
the model is integrated over the pixels, the returned FWHM is the FWHM
of the Gaussian before that integration, which is smaller than the
FWHM of the pixelated image of a source. The integration over a pixel
adds 1/12 pixel**2 to the variance of the profile, so the FWHM of the
pixelated image is approximately ``sqrt(fwhm**2 + 8 * ln(2) / 12)``, or
``sqrt(fwhm**2 + 0.462)``, in pixels.

For example, let's estimate the FWHM of the sources in our example image
defined above::

    >>> from photutils.psf import fit_fwhm
    >>> finder = DAOStarFinder(6.0, 2.0)
    >>> finder_tbl = finder(data)
    >>> xypos = list(zip(finder_tbl['x_centroid'],
    ...                  finder_tbl['y_centroid'], strict=True))
    >>> fwhm = fit_fwhm(data, xypos=xypos, error=error, fit_shape=(5, 5),
    ...                 fwhm=2)
    >>> print(fwhm)
    [2.68576783 2.71388806 2.67836943 2.7036311  2.65485395 2.69755556
     2.70211472 2.69079834 2.69789491 2.7015713 ]

The FWHM of the pixelated image of each source is then::

    >>> fwhm_pixelated = np.sqrt(fwhm**2 + 8 * np.log(2) / 12)
    >>> print(fwhm_pixelated)
    [2.7704597  2.79772881 2.76328806 2.78778034 2.74050134 2.78188859
     2.78630976 2.77533671 2.78221765 2.78578276]


Convenience Gaussian Fitting Function
-------------------------------------

The `photutils.psf` package also provides a convenience function called
:func:`~photutils.psf.fit_2dgaussian` for fitting one or more sources
with a 2D Gaussian PRF model (`~photutils.psf.CircularGaussianPRF`)
using the `~photutils.psf.PSFPhotometry` class. See the function
documentation for more details and examples.


Making Images of Artificial Stars
---------------------------------

The :meth:`~photutils.psf.PSFPhotometry.make_model_image` method makes
an image of the stars that were fit, so it requires photometry results.
To make an image of artificial stars from a PSF model and a table of
positions and fluxes, use :func:`photutils.simulation.make_image`
instead. See :ref:`simulation-artificial-stars` for an example.


API Reference
-------------

:doc:`../reference/psf_api`
