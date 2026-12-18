.. _simulation:

Simulation (`photutils.simulation`)
===================================

Introduction
------------

`photutils.simulation` provides tools for making simulated data. These
tools make simulated astronomical images, source parameter tables,
noise, and WCS objects. The simulations are simple and idealized. They
are not a substitute for an instrument simulator that models a specific
telescope and detector.

These tools are useful for the Photutils documentation examples,
tests, and benchmarks. However, they can also be used for general data
analysis or for users who would like to try out or implement new
methods for Photutils.

A simulated image is usually made with several of these functions. For
example, one might use :func:`~photutils.simulation.make_sources` to
create a table of source parameters, then use
:func:`~photutils.simulation.make_image` to create an image of the
sources, add noise using
:func:`~photutils.simulation.make_gaussian_noise` or
:func:`~photutils.simulation.apply_poisson_noise`, and finally create a
world coordinate system (WCS) using
:func:`~photutils.simulation.make_wcs`.
:func:`~photutils.simulation.make_random_image` combines the first two
steps in one call. It returns both the image and the table of source
parameters. Examples of each step are shown below.

These tools replace those of the deprecated ``photutils.datasets``
subpackage, which will be removed in version 4.0. See
:ref:`whatsnew-3.2-simulation-migration` for how to update code that
uses ``photutils.datasets``.


.. _simulation-images:

Simulating Images
-----------------

For this example, let's simulate an image of 2D Gaussian sources on a
constant background with Gaussian noise.
:func:`~photutils.simulation.make_image` evaluates the model at the
center of each pixel. The sources are therefore made with
`~photutils.psf.GaussianPRF`, which gives the flux of a Gaussian source
integrated over each pixel. To make galaxies that are convolved with a
PSF, see :ref:`simulation-galaxy-image` and :ref:`simulation-psf`.

First, we'll create a table of 2D Gaussian source parameters with random
positions, fluxes, widths, and orientations (``theta``, in degrees)
using :func:`~photutils.simulation.make_sources`. The ``params``
dictionary gives the distribution that each parameter is drawn from. The
fluxes follow a power law, so faint sources are much more common than
bright ones, and the other parameters are drawn from a uniform
distribution between two bounds (see :ref:`simulation-distributions` for
more about these and other distributions)::

    >>> from photutils.psf import GaussianPRF
    >>> from photutils.simulation import PowerLaw, Uniform, make_sources
    >>> model = GaussianPRF()
    >>> shape = (512, 512)
    >>> n_sources = 500
    >>> params = {'flux': PowerLaw(100, 1e4, index=-2.5),
    ...           'x_fwhm': Uniform(1, 3),
    ...           'y_fwhm': Uniform(1, 3),
    ...           'theta': Uniform(0, 180)}
    >>> sources = make_sources(n_sources, shape=shape, params=params,
    ...                        min_separation=5, rng=123)

The source positions are in the ``x`` and ``y`` columns of the table.
The other columns are named after the parameters of the model. Next,
we'll create a simulated image of the sources from the table using
:func:`~photutils.simulation.make_image`::

    >>> from photutils.simulation import make_image
    >>> model_shape = (25, 25)
    >>> data = make_image(shape, model, sources, model_shape=model_shape)

Next, let's add a constant background (``mean=5``) and Gaussian noise
(``sigma=2``) to the image::

    >>> from photutils.simulation import make_gaussian_noise
    >>> noise = make_gaussian_noise(shape, mean=5, sigma=2, rng=456)
    >>> data += noise

Finally, let's plot the simulated image:

.. plot::

    import matplotlib.pyplot as plt
    from astropy.visualization import simple_norm
    from photutils.psf import GaussianPRF
    from photutils.simulation import (PowerLaw, Uniform, make_gaussian_noise,
                                      make_image, make_sources)

    model = GaussianPRF()
    shape = (512, 512)
    n_sources = 500
    params = {'flux': PowerLaw(100, 1e4, index=-2.5),
              'x_fwhm': Uniform(1, 3),
              'y_fwhm': Uniform(1, 3),
              'theta': Uniform(0, 180)}
    sources = make_sources(n_sources, shape=shape, params=params,
                           min_separation=5, rng=123)
    model_shape = (25, 25)
    data = make_image(shape, model, sources, model_shape=model_shape)

    noise = make_gaussian_noise(shape, mean=5, sigma=2, rng=456)
    data += noise

    fig, ax = plt.subplots()
    norm = simple_norm(data, 'sqrt', percent=99)
    ax.imshow(data, norm=norm, origin='lower')
    ax.set_title('Simulated image')


Random Sources in One Call
--------------------------

:func:`~photutils.simulation.make_random_image` makes the table of
random source parameters and the image of the sources in one call. It
works with any 2D model that has x and y position parameters. By
default, the source centers are kept at least half of ``model_shape``
from the image edges, so every source is fully inside the image. Here we
make an image of 100 point sources with random fluxes::

    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import Uniform, make_random_image
    >>> psf_model = CircularGaussianPRF(fwhm=3.0)
    >>> data, sources = make_random_image(
    ...     (512, 512), psf_model, 100,
    ...     params={'flux': Uniform(500, 1000)},
    ...     min_separation=10, rng=0)
    >>> print(sources.colnames)
    ['id', 'x', 'y', 'flux']

If ``model_shape`` is not given, as in this example, each source is
rendered over the bounding box set by its own parameters. The default
border uses the bounding box of the input model. If the widths are also
random, use ``border`` to keep the largest sources fully inside the
image.

The returned table can be input to
:func:`~photutils.simulation.make_image` to render the same sources
again or to compare them with the results of a detection or photometry
method.

.. plot::

    import matplotlib.pyplot as plt
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import Uniform, make_random_image

    psf_model = CircularGaussianPRF(fwhm=3.0)
    data, sources = make_random_image(
        (512, 512), psf_model, 100,
        params={'flux': Uniform(500, 1000)},
        min_separation=10, rng=0)

    fig, ax = plt.subplots()
    ax.imshow(data, origin='lower')
    ax.set_title('Random point sources')


.. _simulation-distributions:

Parameter Distributions
-----------------------

Uniform distributions are a natural choice for positions and
orientations, but not for most physical parameters. Fluxes and sizes
often span several orders of magnitude, and many parameters scatter
around a typical value. Each value of the ``params`` dictionary is a
number, which is used for every source, a list or array with one number
for each source, or one of these distribution classes:

* :class:`~photutils.simulation.Uniform`: a uniform distribution
  between ``lower`` and ``upper``.

* :class:`~photutils.simulation.LogUniform`: a uniform distribution
  of the logarithm of the values, so each factor of 10 between
  ``lower`` and ``upper`` holds the same number of values. A
  log-uniform distribution of fluxes is the same as a uniform
  distribution of magnitudes.

* :class:`~photutils.simulation.PowerLaw`: a probability density
  proportional to ``x**index`` between ``lower`` and ``upper``. For
  example, for sources spread uniformly through space, the number
  brighter than a flux ``S`` is proportional to ``S**-1.5``, so their
  fluxes have ``index=-2.5``.

* :class:`~photutils.simulation.Normal`: a normal distribution with a
  ``mean`` and ``sigma``, optionally truncated at ``lower`` and
  ``upper``.

* :class:`~photutils.simulation.LogNormal`: a log-normal distribution
  with a ``median`` and a ``sigma_dex`` (the standard deviation of
  the base-10 logarithm of the values, in dex), for positive values
  that scatter by a factor. For a scatter given as the standard
  deviation ``sigma`` of the natural logarithm of the values, use
  ``scipy.stats.lognorm(s=sigma, scale=median)`` instead (see
  `scipy.stats.lognorm`), or draw the values with
  `numpy.random.Generator.lognormal`.

Any other distribution with a ``sample(shape, rng)`` method, such as
the `scipy.stats` distributions (e.g., `scipy.stats.Normal`), can also
be used. So can the frozen `scipy.stats` distributions that have an
``rvs(size, random_state)`` method instead, with the parameters set
(e.g., ``scipy.stats.norm(5, 2)``, not ``scipy.stats.norm``, which
draws with its default parameters). All values are drawn from the
random number generator set by ``rng``, so the same integer ``rng``
always gives the same table. Without ``rng``, every call gives a
different table.

Separate calls with the same integer ``rng`` draw the same random
numbers. For example, if positions and fluxes are made in two calls with
``rng=0``, the brightest sources are all on one side of the image. Use
a different integer for each call, or input one random number generator
to all of them::

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> positions = make_sources(100, shape=(512, 512), rng=rng)
    >>> fluxes = make_sources(
    ...     100, params={'flux': Uniform(100, 500)}, rng=rng)

Without ``shape``, :func:`~photutils.simulation.make_sources` makes only
the parameters in ``params``, so known source positions (e.g., from a
catalog) can be combined with random parameters. Here we draw random
fluxes for three catalog positions and render the sources::

    >>> from photutils.simulation import LogUniform
    >>> catalog_params = make_sources(
    ...     3, params={'flux': LogUniform(100, 1e4)}, rng=0)
    >>> catalog_params['x'] = [12.5, 40.1, 77.3]
    >>> catalog_params['y'] = [30.2, 8.9, 64.0]
    >>> data = make_image((512, 512), CircularGaussianPRF(fwhm=3.0),
    ...                   catalog_params, model_shape=15)

In the same way, known values can be combined with random positions by
using a list or array in ``params``. Here we make five stars whose
fluxes are evenly spaced in the logarithm::

    >>> params = {'flux': np.geomspace(100, 1e4, 5)}
    >>> flux_steps = make_sources(5, shape=(512, 512), params=params, rng=0)
    >>> print(np.round(flux_steps['flux'], 1).tolist())
    [100.0, 316.2, 1000.0, 3162.3, 10000.0]

The values in ``params`` have no units. To make an image with units, add
the units to the table before rendering the sources::

    >>> import astropy.units as u
    >>> catalog_params['flux'] <<= u.nJy
    >>> data = make_image((512, 512), CircularGaussianPRF(fwhm=3.0),
    ...                   catalog_params, model_shape=15)
    >>> print(data.unit)
    nJy

Parameters that depend on each other can be computed from the drawn
columns. For example, let's make galaxies with power-law fluxes and
widths that grow with flux, with a log-normal scatter and random axis
ratios and orientations::

    >>> from photutils.simulation import LogNormal, PowerLaw
    >>> params = {'flux': PowerLaw(100, 1e4, index=-2.5),
    ...           'size_scatter': LogNormal(1.0, 0.13),
    ...           'axis_ratio': Uniform(0.2, 1.0),
    ...           'theta': Uniform(0, 180)}
    >>> sources = make_sources(600, shape=(512, 512), params=params,
    ...                        min_separation=10, rng=0)
    >>> # The FWHM is 3 pixels at a flux of 1000 and grows as flux**0.4
    >>> sources['x_fwhm'] = (3.0 * (sources['flux'] / 1000)**0.4
    ...                      * sources['size_scatter'])
    >>> sources['y_fwhm'] = sources['axis_ratio'] * sources['x_fwhm']
    >>> data = make_image((512, 512), GaussianPRF(), sources,
    ...                   model_shape=(61, 61))

The ``size_scatter`` and ``axis_ratio`` columns are not parameters of
the model, so :func:`~photutils.simulation.make_image` ignores them.

.. plot::

    import matplotlib.pyplot as plt
    from astropy.visualization import simple_norm
    from photutils.psf import GaussianPRF
    from photutils.simulation import (LogNormal, PowerLaw, Uniform,
                                      make_image, make_sources)

    params = {'flux': PowerLaw(100, 1e4, index=-2.5),
              'size_scatter': LogNormal(1.0, 0.13),
              'axis_ratio': Uniform(0.2, 1.0),
              'theta': Uniform(0, 180)}
    sources = make_sources(600, shape=(512, 512), params=params,
                           min_separation=10, rng=0)
    # The FWHM is 3 pixels at a flux of 1000 and grows as flux**0.4
    sources['x_fwhm'] = (3.0 * (sources['flux'] / 1000)**0.4
                         * sources['size_scatter'])
    sources['y_fwhm'] = sources['axis_ratio'] * sources['x_fwhm']
    data = make_image((512, 512), GaussianPRF(), sources,
                      model_shape=(61, 61))

    fig, ax = plt.subplots()
    norm = simple_norm(data, 'asinh', percent=99.5)
    ax.imshow(data, norm=norm, origin='lower')
    ax.set_title('Power-law fluxes with flux-dependent sizes')


Source Positions
----------------

By default, the source positions are uniformly distributed within the
image. For other distributions, such as a star cluster, use the
``density`` keyword of :func:`~photutils.simulation.make_sources` or
:func:`~photutils.simulation.make_random_image`. It gives the relative
density of the sources at each position. Only the relative values
matter, so it does not need to be normalized. The density can be:

* a 2D astropy model, e.g.,
  `~astropy.modeling.functional_models.Gaussian2D`.

* a function of the x and y pixel positions.

* a 2D array with the same shape as the image, e.g., an image of a
  galaxy whose light the sources follow.

Here we make an elongated cluster of 300 stars::

    >>> from astropy.modeling.models import Gaussian2D
    >>> cluster = Gaussian2D(x_mean=256, y_mean=256, x_stddev=48,
    ...                      y_stddev=24, theta=np.radians(25))
    >>> sources = make_sources(
    ...     300, shape=(512, 512),
    ...     params={'flux': PowerLaw(100, 1e4, index=-2.0)},
    ...     density=cluster, rng=0)
    >>> data = make_image((512, 512), CircularGaussianPRF(fwhm=2.5),
    ...                   sources, model_shape=15)

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.modeling.models import Gaussian2D
    from astropy.visualization import simple_norm
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import PowerLaw, make_image, make_sources

    cluster = Gaussian2D(x_mean=256, y_mean=256, x_stddev=48,
                         y_stddev=24, theta=np.radians(25))
    sources = make_sources(
        300, shape=(512, 512),
        params={'flux': PowerLaw(100, 1e4, index=-2.0)},
        density=cluster, rng=0)
    data = make_image((512, 512), CircularGaussianPRF(fwhm=2.5),
                      sources, model_shape=15)

    fig, ax = plt.subplots()
    norm = simple_norm(data, 'asinh', percent=99.5)
    ax.imshow(data, norm=norm, origin='lower')
    ax.set_title('Elongated cluster')

No sources are placed outside of the image or within ``border`` of its
edges. If ``min_separation`` is given, the positions are kept at least
that far apart. As in a real cluster, the stars in the core are crowded
and some are blended, while those in the outer parts are resolved.

By default, ``min_separation`` is 0, so sources can overlap by chance,
as in a real image. To ensure the sources are sufficiently separated to
be distinguishable, set it to a few times the FWHM, e.g., 10 pixels for
a FWHM of 3 pixels. This works in sparse scenes, but it cannot make a
dense cluster resolvable. Once the core of a cluster is denser than
about one source per ``pi * min_separation**2`` pixels, most of the
positions drawn there are discarded, so the cluster is more extended
than the distribution it was drawn from. An error is raised if the
sources cannot all be placed. For a less crowded cluster, use fewer
sources or a more extended distribution. For isolated sources, use
uniform positions.

Other cluster profiles can be made from other models. For example, the
projected density of a Plummer cluster with a core radius ``a`` is
proportional to ``(1 + r**2 / a**2)**-2``, which is a
`~astropy.modeling.functional_models.Moffat2D` model with ``gamma=a``
and ``alpha=2``.

Here we place a Plummer cluster of 400 stars with a core radius of 30
pixels on a uniform field of stars. The field stars are kept at least 5
pixels apart. The cluster stars have no minimum separation, so they can
overlap each other and the field stars::

    >>> from astropy.modeling.models import Moffat2D
    >>> from astropy.table import vstack
    >>> plummer = Moffat2D(x_0=256, y_0=256, gamma=30, alpha=2)
    >>> flux = {'flux': PowerLaw(100, 1e4, index=-2.0)}
    >>> field = make_sources(200, shape=(512, 512), params=flux,
    ...                      min_separation=5, rng=0)
    >>> cluster = make_sources(400, shape=(512, 512), params=flux,
    ...                        density=plummer, rng=1)
    >>> stars = vstack([field, cluster], metadata_conflicts='silent')
    >>> stars['id'] = np.arange(len(stars)) + 1
    >>> data = make_image((512, 512), CircularGaussianPRF(fwhm=2.5),
    ...                   stars, model_shape=15)

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.modeling.models import Moffat2D
    from astropy.table import vstack
    from astropy.visualization import simple_norm
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import PowerLaw, make_image, make_sources

    plummer = Moffat2D(x_0=256, y_0=256, gamma=30, alpha=2)
    flux = {'flux': PowerLaw(100, 1e4, index=-2.0)}
    field = make_sources(200, shape=(512, 512), params=flux,
                         min_separation=5, rng=0)
    cluster = make_sources(400, shape=(512, 512), params=flux,
                           density=plummer, rng=1)
    stars = vstack([field, cluster], metadata_conflicts='silent')
    stars['id'] = np.arange(len(stars)) + 1
    data = make_image((512, 512), CircularGaussianPRF(fwhm=2.5),
                      stars, model_shape=15)

    fig, ax = plt.subplots()
    norm = simple_norm(data, 'asinh', percent=99.5)
    ax.imshow(data, norm=norm, origin='lower')
    ax.set_title('Plummer cluster on a uniform field')


Models of Individual Sources
----------------------------

:func:`~photutils.simulation.make_image` renders all the sources in a
table, so the individual models are not needed to make an image. To work
with the sources one at a time, use
:func:`~photutils.simulation.make_source_models`. It returns a list with
one model for each row of the table. Here we make the models of two
blended stars::

    >>> from astropy.table import QTable
    >>> from photutils.simulation import make_source_models
    >>> blend = QTable({'x': [10.0, 13.0], 'y': [10.0, 11.0],
    ...                 'flux': [500.0, 200.0]})
    >>> star, neighbor = make_source_models(
    ...     CircularGaussianPRF(fwhm=3.0), blend)

Each model can be evaluated at any position. For example, this is the
fraction of the light in the central pixel of the first star that comes
from its neighbor::

    >>> contamination = neighbor(10, 10) / (star(10, 10) + neighbor(10, 10))
    >>> print(f'{contamination:.3f}')
    0.021

The models can also be added to make a compound model, e.g., to fit both
stars at the same time with the `astropy.modeling` fitters::

    >>> blend_model = star + neighbor
    >>> blend_model.n_submodels
    2


.. _simulation-poisson-noise:

Poisson Noise
-------------

:func:`~photutils.simulation.make_gaussian_noise` makes only Gaussian
noise. For Poisson noise, use
:func:`~photutils.simulation.apply_poisson_noise` on an image of the
expected counts in each pixel, such as the sum of the source and
background images. Each pixel of the output is a random sample from a
Poisson distribution whose mean is the input pixel value. Gaussian read
noise can then be added::

    >>> from photutils.simulation import apply_poisson_noise
    >>> expected = data + 10.0  # sources plus a constant background
    >>> counts = apply_poisson_noise(expected, rng=0)
    >>> counts += make_gaussian_noise(counts.shape, sigma=3, rng=1)

For an image of Poisson noise with a constant mean, use
``apply_poisson_noise(np.full(shape, mean))``.


Other Types of Noise
--------------------

Other common types of noise can be made from the same two functions.

**Poisson noise with a gain.** Poisson noise applies to counts, such as
detected electrons. If the image has other units, multiply it by the
gain (here in electrons per data unit) before applying the noise, and
then divide by the gain::

    >>> gain = 2.5
    >>> noisy = apply_poisson_noise(expected * gain, rng=0) / gain

**Noise that varies across the image.** To make Gaussian noise with a
different standard deviation in each pixel, input a 2D array as
``sigma``. For example, the noise in a mosaic is lower where more
exposures overlap. Here we combine four exposures that each cover part
of the mosaic. The noise of the mean of ``n`` exposures is the noise of
one exposure divided by the square root of ``n``::

    >>> n_exposures = np.zeros((300, 300))
    >>> for y0 in (0, 100):
    ...     for x0 in (0, 100):
    ...         n_exposures[y0:y0 + 200, x0:x0 + 200] += 1
    >>> error = 4.0 / np.sqrt(n_exposures)
    >>> noise = make_gaussian_noise(error.shape, sigma=error, rng=0)
    >>> corner, center = noise[:100, :100], noise[100:200, 100:200]
    >>> print(f'{np.std(corner):.1f}, {np.std(center):.1f}')
    4.0, 2.0

The noise in the corners, which have one exposure, is twice the noise in
the center, which has four. If this noise is added to an image of
sources, then ``error`` is also the error array to input to the
photometry tools, such as `~photutils.psf.PSFPhotometry`.

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from photutils.simulation import make_gaussian_noise

    n_exposures = np.zeros((300, 300))
    for y0 in (0, 100):
        for x0 in (0, 100):
            n_exposures[y0:y0 + 200, x0:x0 + 200] += 1
    error = 4.0 / np.sqrt(n_exposures)
    noise = make_gaussian_noise(error.shape, sigma=error, rng=0)

    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(9.5, 4.5),
                                   layout='constrained')
    im1 = ax1.imshow(error, vmin=0, origin='lower')
    im2 = ax2.imshow(noise, vmin=-10, vmax=10, origin='lower')
    fig.colorbar(im1, ax=ax1, shrink=0.8)
    fig.colorbar(im2, ax=ax2, shrink=0.8)
    ax1.set_title('Standard deviation (sigma)')
    ax2.set_title('Noise')

**Correlated noise.** The noise in neighboring pixels is correlated in
images that were resampled or combined, e.g., by drizzling. To make
correlated noise, smooth Gaussian noise with a kernel. Smoothing lowers
the noise level, so the kernel is divided by the square root of the sum
of its squared values to keep the standard deviation of the pixels.
Wrapping the image at its edges keeps the noise level the same
everywhere::

    >>> from astropy.convolution import Gaussian2DKernel
    >>> from scipy.ndimage import convolve
    >>> kernel = Gaussian2DKernel(1.0).array
    >>> kernel /= np.sqrt(np.sum(kernel**2))
    >>> noise = make_gaussian_noise((512, 512), sigma=2, rng=0)
    >>> correlated_noise = convolve(noise, kernel, mode='wrap')
    >>> print(f'{np.std(noise):.1f}, {np.std(correlated_noise):.1f}')
    2.0, 2.0

Both images have the same noise level in each pixel, but the sum of the
correlated noise in an aperture varies much more, e.g., about three
times as much for a radius of 5 pixels. Photometric errors that assume
independent pixels are too small for such images.

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.convolution import Gaussian2DKernel
    from scipy.ndimage import convolve
    from photutils.simulation import make_gaussian_noise

    kernel = Gaussian2DKernel(1.0).array
    kernel /= np.sqrt(np.sum(kernel**2))
    noise = make_gaussian_noise((512, 512), sigma=2, rng=0)
    correlated_noise = convolve(noise, kernel, mode='wrap')

    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(9, 4.5),
                                   layout='constrained')
    for ax, image in ((ax1, noise), (ax2, correlated_noise)):
        ax.imshow(image[:100, :100], vmin=-6, vmax=6, origin='lower')
    ax1.set_title('Independent pixels')
    ax2.set_title('Correlated pixels')


.. _simulation-artificial-stars:

Adding Artificial Stars to an Existing Image
--------------------------------------------

Artificial stars with known positions and fluxes are often added to a
real image, e.g., to measure the completeness (the fraction of stars
that are detected) as a function of flux or magnitude, or how accurate
the photometry is. To add them, make an image of only the artificial
stars with :func:`~photutils.simulation.make_image`, and then add it to
the existing image. The inputs are a PSF model and a table with the
position and flux of each star. Any PSF model can be used, including an
ePSF (`~photutils.psf.ImagePSF`) or a gridded PSF model
(`~photutils.psf.GriddedPSFModel`).

In this example, the existing image is a simulated star field, which
stands in for a real image in units of electrons. It has 900 stars, a
sky background of 50 electrons, and read noise::

    >>> import numpy as np
    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import (LogUniform, PowerLaw,
    ...                                   apply_poisson_noise,
    ...                                   make_gaussian_noise, make_image,
    ...                                   make_random_image, make_sources)
    >>> shape = (512, 512)
    >>> psf_model = CircularGaussianPRF(fwhm=3.0)
    >>> field, _ = make_random_image(
    ...     shape, psf_model, 900,
    ...     params={'flux': PowerLaw(200, 50000, index=-2)},
    ...     rng=0)
    >>> image = (apply_poisson_noise(field + 50.0, rng=1)
    ...          + make_gaussian_noise(shape, sigma=5, rng=2))

Next, we add 90 artificial stars. They have random positions and fluxes
made by :func:`~photutils.simulation.make_sources`, but any table with
``x``, ``y``, and ``flux`` columns can be used, e.g., one made from a
catalog::

    >>> star_params = make_sources(
    ...     90, shape=shape,
    ...     params={'flux': LogUniform(200, 5000)},
    ...     min_separation=20, border=10, rng=3)
    >>> star_image = make_image(shape, psf_model, star_params)
    >>> new_image = image + apply_poisson_noise(star_image, rng=4)

The Poisson noise is applied only to the artificial stars because the
existing image already includes its own noise. Poisson noise applies to
counts, so if the image has other units, use the gain as described in
`Other Types of Noise`_. The existing image is not modified.

The new image is then measured in the same way as the existing image,
without using the known positions. Here we detect and fit all the stars
with `~photutils.detection.DAOStarFinder` and
`~photutils.psf.PSFPhotometry`. Two of the finder settings are changed
to find more stars in a crowded field. A larger ``sigma_radius`` makes
the detection kernel wider, so it uses more of the light of faint stars,
and a ``min_separation`` of 0 keeps stars that are close to a brighter
star. We then find the detected star that is closest to each artificial
star. An artificial star is recovered if that distance is smaller than 1
pixel::

    >>> from photutils.detection import DAOStarFinder
    >>> from photutils.psf import PSFPhotometry, SourceGrouper
    >>> from scipy.spatial import KDTree
    >>> finder = DAOStarFinder(threshold=45, fwhm=3.0, sigma_radius=2.0,
    ...                        min_separation=0)
    >>> psfphot = PSFPhotometry(psf_model, (5, 5), finder=finder,
    ...                         grouper=SourceGrouper(6), aperture_radius=4)
    >>> phot = psfphot(new_image - 50.0)
    >>> tree = KDTree(np.transpose((phot['x_fit'], phot['y_fit'])))
    >>> distance, index = tree.query(
    ...     np.transpose((star_params['x'], star_params['y'])))
    >>> recovered = distance < 1

All of the bright stars are recovered, but some of the faint ones are
not::

    >>> bright = star_params['flux'] > 1000
    >>> print(np.sum(recovered & bright), 'of', np.sum(bright))
    44 of 44
    >>> print(np.sum(recovered & ~bright), 'of', np.sum(~bright))
    20 of 46

The missed stars are too faint compared with the noise or too close to a
brighter star. A lower ``threshold`` would recover a few more of them,
but it would also give false detections.

The measured fluxes of the recovered stars can also be compared with
their input fluxes::

    >>> ratio = (phot['flux_fit'][index[recovered]]
    ...          / star_params['flux'][recovered])
    >>> print(f'median={np.median(ratio):.2f}, scatter={np.std(ratio):.2f}')
    median=1.02, scatter=0.10

The largest errors are for two artificial stars that are less than 2
pixels from an existing star. Each pair is measured as one star with
more flux than the artificial star, which also happens to blended stars
in real images.

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from photutils.aperture import CircularAperture
    from photutils.detection import DAOStarFinder
    from photutils.psf import (CircularGaussianPRF, PSFPhotometry,
                               SourceGrouper)
    from photutils.simulation import (LogUniform, PowerLaw,
                                      apply_poisson_noise,
                                      make_gaussian_noise, make_image,
                                      make_random_image, make_sources)
    from scipy.spatial import KDTree

    shape = (512, 512)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    field, _ = make_random_image(
        shape, psf_model, 900,
        params={'flux': PowerLaw(200, 50000, index=-2)}, rng=0)
    image = (apply_poisson_noise(field + 50.0, rng=1)
             + make_gaussian_noise(shape, sigma=5, rng=2))

    star_params = make_sources(
        90, shape=shape, params={'flux': LogUniform(200, 5000)},
        min_separation=20, border=10, rng=3)
    star_image = make_image(shape, psf_model, star_params)
    new_image = image + apply_poisson_noise(star_image, rng=4)

    finder = DAOStarFinder(threshold=45, fwhm=3.0, sigma_radius=2.0,
                           min_separation=0)
    psfphot = PSFPhotometry(psf_model, (5, 5), finder=finder,
                            grouper=SourceGrouper(6), aperture_radius=4)
    phot = psfphot(new_image - 50.0)
    tree = KDTree(np.transpose((phot['x_fit'], phot['y_fit'])))
    xypos = np.transpose((star_params['x'], star_params['y']))
    distance, _ = tree.query(xypos)
    recovered = distance < 1

    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(10, 5.2),
                                   layout='constrained')
    for ax, data in ((ax1, image), (ax2, new_image)):
        ax.imshow(data, vmin=30, vmax=200, origin='lower')
    ax1.set_title('Existing star field')
    ax2.set_title('Artificial stars: recovered (solid), missed (dashed)')
    CircularAperture(xypos[recovered], r=7).plot(ax=ax2, color='white')
    CircularAperture(xypos[~recovered], r=7).plot(ax=ax2, color='orange',
                                                  ls='--')

To measure the completeness as a function of flux, repeat this many
times with new positions and fluxes. Add only a limited number of stars
at a time, so that the artificial stars do not crowd each other or make
the image more crowded than it really is.


Simulating a Star Cluster Image
-------------------------------

The tools above can be combined to make a more realistic image of a
star cluster. In this example, the stars are concentrated toward the
cluster center, the central stars are brighter on average, and the PSF
broadens away from the center. The image includes a sky background,
dark current, a flat-field variation, and Poisson and read noise.

First, we draw the positions of 600 stars from a Gaussian density
profile with a standard deviation of 80 pixels, along with a log-normal
flux scatter for each star (see :ref:`simulation-distributions`)::

    >>> import numpy as np
    >>> from astropy.modeling.models import Gaussian2D
    >>> from photutils.simulation import LogNormal, make_sources
    >>> shape = (512, 512)
    >>> center = (256, 256)
    >>> cluster = Gaussian2D(x_mean=center[0], y_mean=center[1],
    ...                      x_stddev=80, y_stddev=80)
    >>> stars = make_sources(
    ...     600, shape=shape,
    ...     params={'flux_scatter': LogNormal(1.0, 0.43)},
    ...     density=cluster, rng=0)

Parameters that depend on the position are computed from the drawn
columns. Here the median flux (in electrons per second) falls by a
factor of ``exp(1.5)`` (about 4.5) from the center to the outermost
star, and the PSF FWHM grows from 3 pixels at the center to 4.5 pixels
at the image corners::

    >>> radius = np.hypot(stars['x'] - center[0],
    ...                   stars['y'] - center[1])
    >>> stars['flux'] = (100 * np.exp(-1.5 * radius / radius.max())
    ...                  * stars['flux_scatter'])
    >>> stars['fwhm'] = 3.0 + 1.5 * radius / np.hypot(*center)

Next, we render the stars for a 100-second exposure and add the sky
and dark current (20 and 0.02 electrons per second per pixel), a 2%
flat-field variation, Poisson noise, and Gaussian read noise with a
standard deviation of 5 electrons::

    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import (apply_poisson_noise,
    ...                                   make_gaussian_noise, make_image)
    >>> exposure_time = 100  # seconds
    >>> image = exposure_time * make_image(
    ...     shape, CircularGaussianPRF(), stars, model_shape=15)
    >>> image += exposure_time * (20 + 0.02)  # sky and dark current
    >>> image *= make_gaussian_noise(shape, mean=1.0, sigma=0.02, rng=1)
    >>> image = apply_poisson_noise(image, rng=2)
    >>> image += make_gaussian_noise(shape, sigma=5.0, rng=3)

The ``flux`` and ``fwhm`` columns set the parameters of each star. The
``flux_scatter`` column is not a parameter of the model, so
:func:`~photutils.simulation.make_image` ignores it. The ``stars`` table
is the catalog of the input stars, e.g., to compare with the results of
a detection or photometry method.

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.modeling.models import Gaussian2D
    from astropy.visualization import simple_norm
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import (LogNormal, apply_poisson_noise,
                                      make_gaussian_noise, make_image,
                                      make_sources)

    shape = (512, 512)
    center = (256, 256)
    cluster = Gaussian2D(x_mean=center[0], y_mean=center[1],
                         x_stddev=80, y_stddev=80)
    stars = make_sources(
        600, shape=shape,
        params={'flux_scatter': LogNormal(1.0, 0.43)},
        density=cluster, rng=0)

    radius = np.hypot(stars['x'] - center[0], stars['y'] - center[1])
    stars['flux'] = (100 * np.exp(-1.5 * radius / radius.max())
                     * stars['flux_scatter'])
    stars['fwhm'] = 3.0 + 1.5 * radius / np.hypot(*center)

    exposure_time = 100  # seconds
    image = exposure_time * make_image(
        shape, CircularGaussianPRF(), stars, model_shape=15)
    image += exposure_time * (20 + 0.02)  # sky and dark current
    image *= make_gaussian_noise(shape, mean=1.0, sigma=0.02, rng=1)
    image = apply_poisson_noise(image, rng=2)
    image += make_gaussian_noise(shape, sigma=5.0, rng=3)

    fig, ax = plt.subplots(figsize=(6, 6))
    norm = simple_norm(image, 'sqrt', percent=99.5)
    ax.imshow(image, norm=norm, origin='lower')
    ax.set_title('Simulated star cluster')


.. _simulation-galaxy-image:

Simulating a Galaxy Image
-------------------------

:func:`~photutils.simulation.make_galaxy_image` makes an image of
galaxies with fluxes, sizes, and shapes that are typical of a deep
extragalactic field. The fluxes follow a power law that is close to the
observed number counts of faint galaxies, so faint galaxies are much
more common than bright ones. The galaxy sizes grow with flux, with
a log-normal scatter, and the ellipticities and orientations are
random. The galaxies have Sersic profiles, most of them exponential
disks (``n=1``) and the others elliptical galaxies (``n=4``). They are
convolved with the input PSF model, which can be any PSF model that is
integrated over the pixels, such as an ePSF (see :ref:`psf-terminology`).
The function returns an image of the galaxies, with no background or
noise, and a table of the galaxies::

    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import make_galaxy_image
    >>> psf_model = CircularGaussianPRF(fwhm=2.5)
    >>> data, galaxies = make_galaxy_image((512, 512), psf_model, 500, rng=0)
    >>> print(galaxies.colnames)
    ['id', 'x', 'y', 'flux', 'r_eff', 'n', 'ellip', 'theta']

The table is the catalog of the input galaxies, e.g., to compare with
the results of a detection or photometry method. The half-light radii
(``r_eff``) and ellipticities are those of the galaxies before the
convolution with the PSF.

The background and noise are added afterward. For Gaussian noise,
add an image from :func:`~photutils.simulation.make_gaussian_noise`.
For Poisson noise, apply
:func:`~photutils.simulation.apply_poisson_noise` to the expected
counts of the galaxies and the background, then add Gaussian read
noise (see :ref:`simulation-poisson-noise`). Here the galaxy fluxes
are in electrons, on a sky background of 4 electrons per pixel with
a read noise of 2 electrons::

    >>> counts = apply_poisson_noise(data + 4.0, rng=1)
    >>> counts += make_gaussian_noise(data.shape, sigma=2.0, rng=2)

.. plot::

    import matplotlib.pyplot as plt
    from astropy.visualization import simple_norm
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import (apply_poisson_noise, make_galaxy_image,
                                      make_gaussian_noise)

    psf_model = CircularGaussianPRF(fwhm=2.5)
    data, galaxies = make_galaxy_image((512, 512), psf_model, 500, rng=0)
    counts = apply_poisson_noise(data + 4.0, rng=1)
    counts += make_gaussian_noise(data.shape, sigma=2.0, rng=2)

    fig, ax = plt.subplots()
    norm = simple_norm(counts, 'sqrt', percent=99.5)
    ax.imshow(counts, norm=norm, origin='lower')
    ax.set_title('Simulated galaxies with Poisson and read noise')

To change the galaxies, make the table with
:func:`~photutils.simulation.make_galaxy_sources`, edit it, and then
render it with :func:`~photutils.simulation.make_image`. Its ``flux``
keyword sets the distribution of the fluxes, and its other keywords set
where the galaxies are placed, as for
:func:`~photutils.simulation.make_sources`. Here we make a cluster of
galaxies that are all elliptical galaxies and twice as large as the
default::

    >>> from astropy.modeling.models import Moffat2D
    >>> from photutils.simulation import (PowerLaw, SersicSource, make_image,
    ...                                   make_galaxy_sources)
    >>> cluster = Moffat2D(x_0=256, y_0=256, gamma=80, alpha=2)
    >>> galaxies = make_galaxy_sources(
    ...     100, shape=(512, 512), flux=PowerLaw(1e3, 1e5, index=-1.5),
    ...     density=cluster, rng=0)
    >>> galaxies['n'] = 4
    >>> galaxies['r_eff'] *= 2
    >>> data = make_image((512, 512), SersicSource(), galaxies,
    ...                   psf_model=psf_model)


.. _simulation-psf:

Convolving Sources with a PSF
-----------------------------

Stars and galaxies are rendered in different ways by
:func:`~photutils.simulation.make_image`. A star is a point source, so
the PSF model itself is the model of the star. It is evaluated at the
center of each pixel. A galaxy is an extended source. Its model is the
profile of the galaxy without a PSF, and the PSF model is input as the
``psf_model`` keyword::

    >>> from astropy.table import QTable
    >>> star = QTable({'x': [20.0], 'y': [25.0], 'flux': [1000.0]})
    >>> galaxy = QTable({'x': [55.0], 'y': [25.0], 'flux': [5000.0],
    ...                  'r_eff': [4.0], 'n': [4.0], 'ellip': [0.5],
    ...                  'theta': [30.0]})
    >>> data = make_image((51, 81), psf_model, star)
    >>> data += make_image((51, 81), SersicSource(), galaxy,
    ...                    psf_model=psf_model)

The PSF model must already be integrated over the pixels. It can be an
ePSF (`~photutils.psf.ImagePSF` or `~photutils.psf.GriddedPSFModel`) or
an analytic model whose name ends in ``PRF``. A
`~photutils.psf.GriddedPSFModel` is evaluated at the position of each
source, so the PSF can vary across the image.

`~photutils.simulation.SersicSource` is a Sersic profile with a given
total ``flux``, unlike `~astropy.modeling.functional_models.Sersic2D`,
which has a given surface brightness at the half-light radius. Any other
2D model of a surface brightness can also be used, such as
`~astropy.modeling.functional_models.Sersic2D` with the ``model_shape``
keyword.

The ``oversample`` keyword is the number of samples of the source along
each axis of each pixel. With the default of 5, the largest errors for a
Sersic profile are typically less than 1% of the peak pixel value.
Larger values are more accurate but slower. A
`~photutils.simulation.SersicSource` is integrated over the pixels even
without a PSF, because the value of a Sersic profile at the center of a
pixel can be very different from the flux in the pixel. For other models
that are not integrated over the pixels, input ``oversample`` to
integrate them.


.. _simulation-combining:

Combining Source Populations
----------------------------

:func:`~photutils.simulation.make_image` renders the sources of one
model. To make an image of sources with different models, e.g., stars and
galaxies, render each population separately and add the images. Here we
make an image of 300 galaxies with
:func:`~photutils.simulation.make_galaxy_image` and add 100 stars. Both
have the same PSF model::

    >>> import numpy as np
    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import (PowerLaw, make_galaxy_image,
    ...                                   make_gaussian_noise, make_image,
    ...                                   make_sources)
    >>> shape = (512, 512)
    >>> psf_model = CircularGaussianPRF(fwhm=2.5)
    >>> rng = np.random.default_rng(0)
    >>> galaxy_image, galaxies = make_galaxy_image(shape, psf_model, 300,
    ...                                            rng=rng)
    >>> params = {'flux': PowerLaw(200, 1e5, index=-2.0)}
    >>> stars = make_sources(100, shape=shape, params=params, rng=rng)
    >>> data = galaxy_image + make_image(shape, psf_model, stars)

The same random number generator is input to both functions, so the
stars and galaxies have independent random values (see
:ref:`simulation-distributions`). The background and noise are added
once, to the combined image::

    >>> data += make_gaussian_noise(shape, mean=5, sigma=2, rng=rng)

The two tables can be combined into one catalog of the input sources,
e.g., to compare with the results of a detection or photometry method.
Here a ``kind`` column records the type of each source, and the ``id``
column is renumbered so that each ID is unique. The stars have no values
for the galaxy shape columns, so those values are masked. The metadata
of each table includes the time when it was made, so
``metadata_conflicts='silent'`` prevents a warning if the times differ::

    >>> from astropy.table import vstack
    >>> galaxies['kind'] = 'galaxy'
    >>> stars['kind'] = 'star'
    >>> catalog = vstack([galaxies, stars], metadata_conflicts='silent')
    >>> catalog['id'] = np.arange(len(catalog)) + 1
    >>> print(catalog.colnames)
    ['id', 'x', 'y', 'flux', 'r_eff', 'n', 'ellip', 'theta', 'kind']

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import simple_norm
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import (PowerLaw, make_galaxy_image,
                                      make_gaussian_noise, make_image,
                                      make_sources)

    shape = (512, 512)
    psf_model = CircularGaussianPRF(fwhm=2.5)
    rng = np.random.default_rng(0)
    galaxy_image, galaxies = make_galaxy_image(shape, psf_model, 300,
                                               rng=rng)
    params = {'flux': PowerLaw(200, 1e5, index=-2.0)}
    stars = make_sources(100, shape=shape, params=params, rng=rng)
    data = galaxy_image + make_image(shape, psf_model, stars)
    data += make_gaussian_noise(shape, mean=5, sigma=2, rng=rng)

    fig, ax = plt.subplots()
    norm = simple_norm(data, 'sqrt', percent=99.5)
    ax.imshow(data, norm=norm, origin='lower')
    ax.set_title('Simulated stars and galaxies')

The ``min_separation`` keyword applies only to the positions drawn in
one call, so it cannot keep the stars in the example above apart from
the galaxies. To keep all the sources at least ``min_separation`` apart,
draw the positions of all of them in one call to
:func:`~photutils.simulation.make_sources` and split the table into
the populations. The other parameters of each population are made
without ``shape``, so those tables have no position columns::

    >>> from astropy.table import hstack
    >>> from photutils.simulation import SersicSource, make_galaxy_sources
    >>> rng = np.random.default_rng(0)
    >>> n_stars = 100
    >>> n_galaxies = 300
    >>> positions = make_sources(n_stars + n_galaxies, shape=shape,
    ...                          min_separation=10, rng=rng)
    >>> stars = make_sources(n_stars, params=params, rng=rng)
    >>> galaxies = make_galaxy_sources(n_galaxies, rng=rng)
    >>> stars.remove_column('id')
    >>> galaxies.remove_column('id')
    >>> stars = hstack([positions[:n_stars], stars],
    ...                metadata_conflicts='silent')
    >>> galaxies = hstack([positions[n_stars:], galaxies],
    ...                   metadata_conflicts='silent')
    >>> data = make_image(shape, psf_model, stars)
    >>> data += make_image(shape, SersicSource(), galaxies,
    ...                    psf_model=psf_model)

The ``id`` column comes from the table of positions, so the IDs are
already unique across the populations. The smallest separation between
any two sources is at least ``min_separation``::

    >>> from scipy.spatial import KDTree
    >>> xy = np.transpose((positions['x'], positions['y']))
    >>> distance, _ = KDTree(xy).query(xy, k=2)
    >>> print(f'{distance[:, 1].min():.1f}')
    10.0

A single ``min_separation`` must be the largest separation needed by any
pair of sources. If, e.g., stars may be close to each other but must be
farther from the galaxies, draw the galaxies first. Then draw extra star
positions and keep only those that are far enough from every galaxy
(e.g., using `scipy.spatial.KDTree`).


Simulating a WCS
----------------

We can also create a simulated world coordinate system (WCS) for an
image using :func:`~photutils.simulation.make_wcs`. By default, it is
a tangent-plane WCS in the ICRS frame, with the reference pixel at the
center of the image at (RA, Dec) = (0, 0) degrees, 0.1 arcsec pixels,
north along +y, and east along -x::

    >>> from photutils.simulation import make_wcs
    >>> wcs = make_wcs(shape)
    >>> wcs.pixel_to_world(0, 0)
    <SkyCoord (ICRS): (ra, dec) in deg
        (0.00709722, -0.00709722)>

The ``sky_center``, ``pixel_scale``, and ``position_angle`` keywords
set the reference position, the pixel scale, and the position angle of
the +y axis (measured from north through east). A Galactic ``sky_center``
gives a WCS in the Galactic frame, with the position angle measured from
Galactic north::

    >>> import astropy.units as u
    >>> from astropy.coordinates import SkyCoord
    >>> sky_center = SkyCoord(30.0, -40.0, unit='deg', frame='galactic')
    >>> wcs = make_wcs(shape, sky_center=sky_center,
    ...                pixel_scale=0.05 * u.arcsec,
    ...                position_angle=30 * u.deg)
    >>> print(wcs.wcs.ctype)
    ['GLON-TAN', 'GLAT-TAN']

:func:`~photutils.simulation.make_gwcs` takes the same keywords and
returns the equivalent generalized WCS (`gwcs.wcs.WCS`) object:

.. doctest-requires:: gwcs

    >>> from photutils.simulation import make_gwcs
    >>> gwcs = make_gwcs(shape)
    >>> gwcs.pixel_to_world(0, 0)
    <SkyCoord (ICRS): (ra, dec) in deg
        (0.00709722, -0.00709722)>


API Reference
-------------

:doc:`../reference/simulation_api`
