# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Probability distributions for drawing random source parameters.

Each class has a ``sample`` method with the same ``shape`` and ``rng``
keywords as the ``sample`` method of the `scipy.stats` distributions
(e.g., `scipy.stats.Normal`), so the classes and those distributions
can be used interchangeably as the values of the
``params`` dictionary of
`~photutils.simulation.make_sources` and
`~photutils.simulation.make_random_image`. The keywords are
keyword-only. The frozen `scipy.stats` distributions that have an
``rvs(size, random_state)`` method instead (e.g.,
``scipy.stats.norm(0, 1)``) can also be used.
"""

import numpy as np

from photutils.utils._repr import make_repr, make_str
from photutils.utils._validation import validate_number, validate_real

__all__ = ['LogNormal', 'LogUniform', 'Normal', 'PowerLaw', 'Uniform']


def _shape_to_size(shape):
    """
    Convert a ``sample`` shape to a NumPy ``size``.

    Parameters
    ----------
    shape : int or tuple of int
        The output shape. An empty tuple gives a single value.

    Returns
    -------
    size : int, tuple of int, or `None`
        The NumPy ``size``, which is `None` for a single value.
    """
    return None if shape == () else shape


def _is_distribution(obj):
    """
    Return whether an object has a ``sample`` or an ``rvs`` method.

    Parameters
    ----------
    obj : object
        The object to check.

    Returns
    -------
    result : bool
        Whether ``obj`` can be used as a distribution.
    """
    # Some array-like objects (e.g., a pandas Series) have an unrelated
    # sample method
    if hasattr(obj, '__array__'):
        return False
    return any(callable(getattr(obj, name, None))
               for name in ('sample', 'rvs'))


def _draw_samples(distribution, n_samples, rng):
    """
    Draw random values from a distribution.

    The ``sample(shape, rng)`` method is used if the distribution
    has one, as the distribution classes of `photutils.simulation`
    and the `scipy.stats` distributions (e.g., `scipy.stats.Normal`)
    do. Otherwise the ``rvs(size, random_state)`` method of a frozen
    `scipy.stats` distribution (e.g., ``scipy.stats.norm(0, 1)``) is
    used.

    Parameters
    ----------
    distribution : object
        The distribution, with a ``sample`` or an ``rvs`` method.

    n_samples : int
        The number of values to draw along the first axis.

    rng : `numpy.random.Generator`
        The random number generator.

    Returns
    -------
    values : `~numpy.ndarray`
        The random values.
    """
    if callable(getattr(distribution, 'sample', None)):
        return distribution.sample(shape=(n_samples,), rng=rng)
    return distribution.rvs(size=n_samples, random_state=rng)


def _validate_bounds(lower, upper):
    """
    Validate that ``lower`` is not larger than ``upper``.

    Parameters
    ----------
    lower, upper : float
        The bounds.

    Raises
    ------
    ValueError
        If ``lower`` is larger than ``upper``.
    """
    if lower > upper:
        msg = 'lower must not be larger than upper'
        raise ValueError(msg)


class Uniform:
    """
    A uniform distribution between a lower and an upper bound.

    Values are drawn from the half-open interval ``[lower, upper)``. If
    ``lower`` equals ``upper``, every value is ``lower``.

    Parameters
    ----------
    lower : float
        The lower bound.

    upper : float
        The upper bound. It must not be smaller than ``lower``.

    Raises
    ------
    TypeError
        If ``lower`` or ``upper`` is not a real number.

    ValueError
        If ``lower`` or ``upper`` is not finite, or if ``lower`` is
        larger than ``upper``.

    See Also
    --------
    LogUniform

    Examples
    --------
    >>> from photutils.simulation import Uniform
    >>> dist = Uniform(0, 180)
    >>> dist.sample(shape=3, rng=0)  # doctest: +FLOAT_CMP
    array([114.65310372,  48.56160848,   7.37523431])

    Every value between the bounds is equally likely:

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        from photutils.simulation import Uniform

        dist = Uniform(0, 180)
        values = dist.sample(shape=100_000, rng=0)

        fig, ax = plt.subplots()
        ax.hist(values, bins=48, range=(-30, 210), histtype='step',
                linewidth=2)
        ax.set_xlabel('Value')
        ax.set_ylabel('Number of values')
        ax.set_title('Uniform(0, 180)')
    """

    def __init__(self, lower, upper):
        self.lower = validate_real(lower, 'lower')
        self.upper = validate_real(upper, 'upper')
        _validate_bounds(self.lower, self.upper)

    def __repr__(self):
        return make_repr(self, ('lower', 'upper'))

    def __str__(self):
        return make_str(self, ('lower', 'upper'))

    def sample(self, *, shape=(), rng=None):
        """
        Draw random values from the distribution.

        Parameters
        ----------
        shape : int or tuple of int, optional
            The output shape. The default, ``()``, gives a single
            value.

        rng : `None`, int, or `numpy.random.Generator`, optional
            The random number generator, or the seed used to create
            one. An int (e.g., ``rng=0``) seeds a new
            `numpy.random.Generator`, so the same int always gives the
            same results. If `None`, the generator is seeded with fresh
            entropy from the operating system, so the results differ
            every time. A `numpy.random.Generator` is used as is, so
            repeated calls continue its random stream. Any other input
            accepted by `numpy.random.default_rng` (e.g., a sequence of
            ints or a `numpy.random.SeedSequence`) is also allowed.

        Returns
        -------
        values : float or `~numpy.ndarray`
            The random values.
        """
        size = _shape_to_size(shape)
        rng = np.random.default_rng(rng)
        return rng.uniform(self.lower, self.upper, size)


class LogUniform:
    """
    A log-uniform distribution between a positive lower and upper bound.

    The logarithm of the values is uniformly distributed between the
    logarithms of the bounds, so each factor of 10 between ``lower`` and
    ``upper`` holds the same number of values. This is often used for
    fluxes or sizes that span several orders of magnitude. A log-uniform
    distribution of fluxes is the same as a uniform distribution of
    magnitudes. If ``lower`` equals ``upper``, every value is ``lower``.

    Parameters
    ----------
    lower : float
        The positive lower bound.

    upper : float
        The upper bound. It must not be smaller than ``lower``.

    Raises
    ------
    TypeError
        If ``lower`` or ``upper`` is not a real number.

    ValueError
        If ``lower`` or ``upper`` is not finite and positive, or if
        ``lower`` is larger than ``upper``.

    See Also
    --------
    Uniform, PowerLaw

    Examples
    --------
    >>> from photutils.simulation import LogUniform
    >>> dist = LogUniform(10, 1e5)
    >>> dist.sample(shape=3, rng=0)  # doctest: +FLOAT_CMP
    array([3530.58563041,  119.99049779,   14.58458567])

    In equal-width bins, most of the values are close to the lower
    bound. In logarithmic bins, the distribution is flat:

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        import numpy as np
        from photutils.simulation import LogUniform

        dist = LogUniform(10, 1e5)
        values = dist.sample(shape=100_000, rng=0)

        fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(9, 4),
                                       layout='constrained')
        ax1.hist(values, bins=40, histtype='step', linewidth=2)
        ax1.set_yscale('log')
        ax1.set_title('Equal-width bins')
        ax2.hist(values, bins=np.geomspace(10, 1e5, 41), histtype='step',
                 linewidth=2)
        ax2.set_xscale('log')
        ax2.set_title('Logarithmic bins')
        for ax in (ax1, ax2):
            ax.set_xlabel('Value')
            ax.set_ylabel('Number of values')
        fig.suptitle('LogUniform(10, 1e5)')
    """

    def __init__(self, lower, upper):
        self.lower = validate_number(lower, 'lower')
        self.upper = validate_number(upper, 'upper')
        _validate_bounds(self.lower, self.upper)

    def __repr__(self):
        return make_repr(self, ('lower', 'upper'))

    def __str__(self):
        return make_str(self, ('lower', 'upper'))

    def sample(self, *, shape=(), rng=None):
        """
        Draw random values from the distribution.

        Parameters
        ----------
        shape : int or tuple of int, optional
            The output shape. The default, ``()``, gives a single
            value.

        rng : `None`, int, or `numpy.random.Generator`, optional
            The random number generator, or the seed used to create
            one. An int (e.g., ``rng=0``) seeds a new
            `numpy.random.Generator`, so the same int always gives the
            same results. If `None`, the generator is seeded with fresh
            entropy from the operating system, so the results differ
            every time. A `numpy.random.Generator` is used as is, so
            repeated calls continue its random stream. Any other input
            accepted by `numpy.random.default_rng` (e.g., a sequence of
            ints or a `numpy.random.SeedSequence`) is also allowed.

        Returns
        -------
        values : float or `~numpy.ndarray`
            The random values.
        """
        size = _shape_to_size(shape)
        rng = np.random.default_rng(rng)
        values = np.exp(rng.uniform(np.log(self.lower), np.log(self.upper),
                                    size))

        # Rounding can put a value just outside of the bounds
        return np.clip(values, self.lower, self.upper)


class PowerLaw:
    """
    A power-law distribution between a positive lower and upper bound.

    The probability density is proportional to ``x**index`` between
    ``lower`` and ``upper`` and zero elsewhere. For example, for sources
    spread uniformly through space, the number brighter than a flux
    ``S`` is proportional to ``S**-1.5``, so their fluxes have a density
    proportional to ``S**-2.5`` (``index=-2.5``). In terms of
    magnitudes, a slope ``alpha`` of the base-10 logarithm of the number
    counts per magnitude corresponds to ``index = -(2.5 * alpha + 1)``.
    For sources at the same distance, the faint end of a Schechter
    luminosity function is a power law whose ``index`` equals the
    faint-end slope, e.g., ``index=-2`` for the steep faint ends of the
    rest-frame ultraviolet luminosity functions of high-redshift
    galaxies. Unlike the exponential decline of a Schechter function at
    high luminosities, this distribution has a sharp cutoff at
    ``upper``. An ``index`` of -1 gives a log-uniform distribution, and
    an ``index`` of 0 gives a uniform distribution. If ``lower`` equals
    ``upper``, every value is ``lower``.

    Parameters
    ----------
    lower : float
        The positive lower bound.

    upper : float
        The upper bound. It must not be smaller than ``lower``.

    index : float
        The power-law index of the probability density.

    Raises
    ------
    TypeError
        If ``lower``, ``upper``, or ``index`` is not a real number.

    ValueError
        If ``lower`` or ``upper`` is not finite and positive, if
        ``lower`` is larger than ``upper``, or if ``index`` is not
        finite.

    See Also
    --------
    LogUniform

    Examples
    --------
    >>> from photutils.simulation import PowerLaw
    >>> dist = PowerLaw(10, 1e5, index=-2.5)
    >>> dist.sample(shape=3, rng=0)  # doctest: +FLOAT_CMP
    array([19.65008886, 12.33199687, 10.28283632])

    On logarithmic axes, the probability density is a straight line
    whose slope is ``index``. A more negative ``index`` gives fewer
    large values:

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        import numpy as np
        from photutils.simulation import PowerLaw

        rng = np.random.default_rng(0)
        bins = np.geomspace(10, 1000, 31)

        fig, ax = plt.subplots()
        for index in (0, -1, -2.5):
            dist = PowerLaw(10, 1000, index=index)
            values = dist.sample(shape=100_000, rng=rng)
            ax.hist(values, bins=bins, density=True, histtype='step',
                    linewidth=2, label=f'index={index}')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability density')
        ax.set_title('PowerLaw(10, 1000, index)')
        ax.legend()
    """

    def __init__(self, lower, upper, index):
        self.lower = validate_number(lower, 'lower')
        self.upper = validate_number(upper, 'upper')
        _validate_bounds(self.lower, self.upper)
        self.index = validate_real(index, 'index')

    def __repr__(self):
        return make_repr(self, ('lower', 'upper', 'index'))

    def __str__(self):
        return make_str(self, ('lower', 'upper', 'index'))

    def sample(self, *, shape=(), rng=None):
        """
        Draw random values from the distribution.

        Parameters
        ----------
        shape : int or tuple of int, optional
            The output shape. The default, ``()``, gives a single
            value.

        rng : `None`, int, or `numpy.random.Generator`, optional
            The random number generator, or the seed used to create
            one. An int (e.g., ``rng=0``) seeds a new
            `numpy.random.Generator`, so the same int always gives the
            same results. If `None`, the generator is seeded with fresh
            entropy from the operating system, so the results differ
            every time. A `numpy.random.Generator` is used as is, so
            repeated calls continue its random stream. Any other input
            accepted by `numpy.random.default_rng` (e.g., a sequence of
            ints or a `numpy.random.SeedSequence`) is also allowed.

        Returns
        -------
        values : float or `~numpy.ndarray`
            The random values.
        """
        size = _shape_to_size(shape)
        rng = np.random.default_rng(rng)
        u = rng.uniform(size=size)
        log_ratio = np.log(self.upper / self.lower)
        exponent = self.index + 1.0

        # Invert the cumulative distribution relative to the lower bound
        # for a negative exponent and to the upper bound for a positive
        # one. The argument of expm1 is then never positive, so it does
        # not overflow for a steep power law.
        if exponent == 0:
            values = self.lower * np.exp(u * log_ratio)
        elif exponent < 0:
            scale = np.expm1(exponent * log_ratio)
            values = self.lower * np.exp(np.log1p(u * scale) / exponent)
        else:
            scale = np.expm1(-exponent * log_ratio)
            # The logarithm is -inf if u is 0 and the power law is steep.
            # The clipping below then gives the lower bound.
            with np.errstate(divide='ignore'):
                log_values = np.log1p((1.0 - u) * scale) / exponent
            values = self.upper * np.exp(log_values)

        # Rounding can put a value just outside of the bounds
        return np.clip(values, self.lower, self.upper)


class Normal:
    """
    A normal (Gaussian) distribution, optionally truncated.

    If ``lower`` or ``upper`` is given, the distribution is truncated at
    that bound, so every value is within the bounds and the shape of the
    distribution between the bounds is unchanged.

    Parameters
    ----------
    mean : float
        The mean of the untruncated distribution.

    sigma : float
        The nonnegative standard deviation of the untruncated
        distribution.

    lower : float or `None`, optional
        The lower truncation bound. If `None`, the distribution is not
        truncated below.

    upper : float or `None`, optional
        The upper truncation bound. If `None`, the distribution is not
        truncated above.

    Raises
    ------
    TypeError
        If ``mean``, ``sigma``, ``lower``, or ``upper`` is not a real
        number.

    ValueError
        If ``mean``, ``lower``, or ``upper`` is not finite, if ``sigma``
        is negative or not finite, if ``lower`` is not smaller than
        ``upper``, or if ``sigma`` is zero and ``mean`` is outside of
        the bounds.

    See Also
    --------
    LogNormal

    Examples
    --------
    >>> from photutils.simulation import Normal
    >>> dist = Normal(3.0, 0.5, lower=2.0)
    >>> dist.sample(shape=3, rng=0)  # doctest: +FLOAT_CMP
    array([3.1862247 , 2.71803247, 2.2341227 ])

    A truncated distribution has no values outside of its bounds.
    Its probability density is larger between them because the total
    probability is always 1:

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        import numpy as np
        from photutils.simulation import Normal

        rng = np.random.default_rng(0)
        dists = {'Normal(3, 0.5)': Normal(3, 0.5),
                 'Normal(3, 0.5, lower=2.5)': Normal(3, 0.5, lower=2.5)}

        fig, ax = plt.subplots()
        for label, dist in dists.items():
            values = dist.sample(shape=100_000, rng=rng)
            ax.hist(values, bins=80, range=(1, 5), density=True,
                    histtype='step', linewidth=2, label=label)
        ax.set_xlabel('Value')
        ax.set_ylabel('Probability density')
        ax.set_ylim(0, 1.2)
        ax.legend(loc='upper left')
    """

    def __init__(self, mean, sigma, *, lower=None, upper=None):
        self.mean = validate_real(mean, 'mean')
        self.sigma = validate_number(sigma, 'sigma', allow_zero=True)
        self.lower = None if lower is None else validate_real(lower, 'lower')
        self.upper = None if upper is None else validate_real(upper, 'upper')
        if (self.lower is not None and self.upper is not None
                and self.lower >= self.upper):
            msg = 'lower must be smaller than upper'
            raise ValueError(msg)
        if self.sigma == 0 and (
                (self.lower is not None and self.mean < self.lower)
                or (self.upper is not None and self.mean > self.upper)):
            msg = 'mean must be within the bounds if sigma is zero'
            raise ValueError(msg)

    def __repr__(self):
        return make_repr(self, ('mean', 'sigma', 'lower', 'upper'))

    def __str__(self):
        return make_str(self, ('mean', 'sigma', 'lower', 'upper'))

    def sample(self, *, shape=(), rng=None):
        """
        Draw random values from the distribution.

        Parameters
        ----------
        shape : int or tuple of int, optional
            The output shape. The default, ``()``, gives a single
            value.

        rng : `None`, int, or `numpy.random.Generator`, optional
            The random number generator, or the seed used to create
            one. An int (e.g., ``rng=0``) seeds a new
            `numpy.random.Generator`, so the same int always gives the
            same results. If `None`, the generator is seeded with fresh
            entropy from the operating system, so the results differ
            every time. A `numpy.random.Generator` is used as is, so
            repeated calls continue its random stream. Any other input
            accepted by `numpy.random.default_rng` (e.g., a sequence of
            ints or a `numpy.random.SeedSequence`) is also allowed.

        Returns
        -------
        values : float or `~numpy.ndarray`
            The random values.
        """
        size = _shape_to_size(shape)
        rng = np.random.default_rng(rng)
        if (self.lower is None and self.upper is None) or self.sigma == 0:
            return rng.normal(self.mean, self.sigma, size)

        # Import here because scipy.stats is slow to import and is
        # needed only for a truncated distribution
        from scipy.stats import truncnorm

        lower = -np.inf if self.lower is None else self.lower
        upper = np.inf if self.upper is None else self.upper
        a = (lower - self.mean) / self.sigma
        b = (upper - self.mean) / self.sigma
        return truncnorm.rvs(a, b, loc=self.mean, scale=self.sigma,
                             size=size, random_state=rng)


class LogNormal:
    """
    A log-normal distribution.

    The natural logarithm of the values is normally distributed with
    a mean of ``log(median)`` and a standard deviation of ``sigma``,
    so the values are multiplicatively scattered around ``median``.
    This is often used for sizes or other positive quantities that
    scatter by a factor rather than by an amount. A scatter of
    ``sigma`` is a factor of ``exp(sigma)`` at one standard deviation,
    e.g., a factor of about 1.22 for ``sigma=0.2``. For a small
    ``sigma``, it is approximately the fractional scatter of the values.

    Parameters
    ----------
    median : float
        The positive median of the distribution. The mean of the values
        is ``median * exp(sigma**2 / 2)``.

    sigma : float
        The nonnegative standard deviation of the natural logarithm of
        the values. Unlike the ``sigma`` of `Normal`, it is not in the
        units of the values.

    Raises
    ------
    TypeError
        If ``median`` or ``sigma`` is not a real number.

    ValueError
        If ``median`` is not finite and positive or if ``sigma`` is
        negative or not finite.

    See Also
    --------
    Normal

    Notes
    -----
    This is the standard definition of the log-normal distribution,
    as in `numpy.random.Generator.lognormal` with ``mean=log(median)``
    and `scipy.stats.lognorm` with ``s=sigma`` and ``scale=median``.

    A scatter given in dex, the standard deviation ``sigma_dex`` of
    the base-10 logarithm of the values, is converted with ``sigma =
    sigma_dex * log(10)``, e.g., ``sigma=0.23`` for 0.1 dex. A scatter
    given in magnitudes, ``sigma_mag``, is converted with ``sigma = 0.4
    * log(10) * sigma_mag``, e.g., ``sigma=0.092`` for 0.1 mag.

    Examples
    --------
    >>> from photutils.simulation import LogNormal
    >>> dist = LogNormal(2.0, 0.2)
    >>> dist.sample(shape=3, rng=0)  # doctest: +FLOAT_CMP
    array([2.05092975, 1.94785001, 2.27329816])

    The distribution has a tail toward large values that is longer for a
    larger ``sigma``. In logarithmic bins, the distribution is symmetric
    around the median (dashed line):

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        import numpy as np
        from photutils.simulation import LogNormal

        rng = np.random.default_rng(0)

        fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(9, 4),
                                       layout='constrained')
        for sigma in (0.25, 0.5, 0.8):
            dist = LogNormal(2, sigma)
            values = dist.sample(shape=100_000, rng=rng)
            kwargs = {'histtype': 'step', 'linewidth': 2,
                      'label': f'sigma={sigma}'}
            # Values larger than 10 (about 2% for sigma=0.8) are not
            # shown
            ax1.hist(values, bins=np.linspace(0, 10, 81), **kwargs)
            ax2.hist(values, bins=np.geomspace(0.1, 40, 81), **kwargs)
        ax1.set_title('Equal-width bins')
        ax2.set_xscale('log')
        ax2.set_title('Logarithmic bins')
        for ax in (ax1, ax2):
            ax.axvline(2, color='black', linestyle='dashed')
            ax.set_xlabel('Value')
            ax.set_ylabel('Number of values')
            ax.legend()
        fig.suptitle('LogNormal(2, sigma)')
    """

    def __init__(self, median, sigma):
        self.median = validate_number(median, 'median')
        self.sigma = validate_number(sigma, 'sigma', allow_zero=True)

    def __repr__(self):
        return make_repr(self, ('median', 'sigma'))

    def __str__(self):
        return make_str(self, ('median', 'sigma'))

    def sample(self, *, shape=(), rng=None):
        """
        Draw random values from the distribution.

        Parameters
        ----------
        shape : int or tuple of int, optional
            The output shape. The default, ``()``, gives a single
            value.

        rng : `None`, int, or `numpy.random.Generator`, optional
            The random number generator, or the seed used to create
            one. An int (e.g., ``rng=0``) seeds a new
            `numpy.random.Generator`, so the same int always gives the
            same results. If `None`, the generator is seeded with fresh
            entropy from the operating system, so the results differ
            every time. A `numpy.random.Generator` is used as is, so
            repeated calls continue its random stream. Any other input
            accepted by `numpy.random.default_rng` (e.g., a sequence of
            ints or a `numpy.random.SeedSequence`) is also allowed.

        Returns
        -------
        values : float or `~numpy.ndarray`
            The random values.
        """
        size = _shape_to_size(shape)
        rng = np.random.default_rng(rng)
        return rng.lognormal(np.log(self.median), self.sigma, size)
