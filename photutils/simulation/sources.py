# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for making tables of model parameters or making models from a
table of model parameters.
"""

from collections.abc import Mapping

import astropy.units as u
import numpy as np
from astropy.modeling import Model
from astropy.table import QTable, Table

from photutils.simulation._positions import (make_density_image,
                                             make_random_xycoords)
from photutils.simulation.distributions import (LogNormal, PowerLaw, Uniform,
                                                _draw_samples,
                                                _is_distribution)
from photutils.utils._misc import _get_meta
from photutils.utils._validation import (as_pair, validate_int,
                                         validate_number, validate_plain_array,
                                         validate_real)

__all__ = ['make_galaxy_sources', 'make_source_models', 'make_sources']


def make_sources(n_sources, *, shape=None, params=None, density=None,
                 min_separation=0, border=0, rng=None):
    """
    Make a table of simulated sources with random positions and model
    parameters.

    Each parameter in ``params`` is drawn from its given distribution
    (e.g., `~photutils.simulation.Uniform` or
    `~photutils.simulation.LogUniform`), is the same for every source
    if it is a number, or is the given value for each source if it is
    an array, and is added as a column in the order given. If ``shape``
    is given, random x and y positions within an image of that
    shape are also made, and they are added as the first columns after
    the source ``id``. The positions are uniformly distributed unless
    ``density`` is given, e.g., to make a star cluster. Without
    ``shape``, no positions are made, so the parameters can be used with
    positions from a catalog or from another source.

    Parameters
    ----------
    n_sources : int
        The number of sources to generate.

    shape : 2-tuple of int, int, or `None`, optional
        The (ny, nx) shape of the image in which random source positions
        are made. If a single integer is provided, it is used for both
        dimensions. If `None`, no positions are made, the
        ``min_separation`` and ``border`` keywords are ignored, and
        ``density`` must be `None`.

    params : dict-like or `None`, optional
        A dictionary that maps the names of model parameters to their
        values. Each value is a number, which is used for every source,
        a list or 1D array with one number for each source, which is
        used in the given order, or a distribution that the values of
        the sources are drawn from. A ``(lower, upper)`` tuple is not
        allowed. Use ``Uniform(lower, upper)`` for a uniform range. A
        distribution must have a ``sample(shape, rng)`` method, as the
        distribution classes of `photutils.simulation` (e.g.,
        `~photutils.simulation.Uniform`,
        `~photutils.simulation.LogUniform`,
        `~photutils.simulation.PowerLaw`,
        `~photutils.simulation.Normal`, and
        `~photutils.simulation.LogNormal`) and the `scipy.stats`
        distributions (e.g., `scipy.stats.Normal`) do, or an ``rvs(size,
        random_state)`` method, as the frozen `scipy.stats`
        distributions (e.g., ``scipy.stats.norm(0, 1)``) do. The values
        have no units. Random values are drawn from the random number
        generator set by ``rng``, and each parameter is added as a
        column in the order of the dictionary. The name ``id`` cannot be
        used because it is the name of the ID column. If ``shape`` is
        given, ``x`` and ``y`` also cannot be used because they are the
        names of the position columns. If `None`, no parameters other
        than the positions are made.

    density : 2D `~numpy.ndarray`, 2D `~astropy.modeling.Model`, \
            callable, or `None`, optional
        The relative density of the sources, which sets where they are
        placed. It can be:

        * a 2D array with the same shape as the image, e.g., an image of
          the light that the sources follow.

        * a 2D astropy model, e.g.,
          `~astropy.modeling.functional_models.Gaussian2D` for an
          elongated star cluster, or
          `~astropy.modeling.functional_models.Moffat2D` with
          ``alpha=2`` for a Plummer cluster whose core radius is
          ``gamma``.

        * a function that takes float arrays of the x and y pixel
          positions and returns an array of the same shape.

        A model or function is evaluated at the center of each pixel.
        Only the relative values matter, so ``density`` does not need to
        be normalized, and its units (if any) are ignored. The positions
        are uniformly distributed within each pixel, so structure
        smaller than a pixel is not reproduced. For a dense
        distribution, such as a star cluster, use a small
        ``min_separation`` to keep its shape (see ``min_separation``).
        If `None`, the sources are uniformly distributed. This keyword
        requires ``shape``.

    min_separation : float, optional
        The minimum separation in pixels between the centers of two
        sources. If 0, no sources are discarded for being close
        together, so sources can overlap by chance, as in a real image.
        To keep sources far enough apart to be told apart, use a few
        times their FWHM. If the minimum separation is too large for
        all of the sources to be placed, an error is raised. Positions
        within ``min_separation`` of an earlier position are discarded,
        so with ``density`` the dense parts of the distribution are
        thinned out. Once the core of a cluster is denser than about one
        source per ``pi * min_separation**2`` square pixels, most
        positions drawn there are discarded, and the cluster is more
        extended than the distribution it was drawn from. A large
        ``min_separation`` therefore cannot make a dense cluster
        resolvable. As in a real cluster, a crowded core with blended
        sources is expected, so use a small ``min_separation`` (e.g.,
        the default of 0) to keep the shape of the distribution. This
        keyword is ignored if ``shape`` is `None`.

    border : tuple of 2 int or int, optional
        The (ny, nx) width in pixels of the border along the image edges
        where no source centers are placed. If a single integer is
        provided, it is used for both dimensions. Pixel centers are at
        integer coordinates, so the image spans ``-0.5`` to ``shape -
        0.5`` along each axis. The x positions are in the half-open
        interval ``[nx_border - 0.5, shape[1] - nx_border - 0.5)`` and
        the y positions are in ``[ny_border - 0.5, shape[0] - ny_border
        - 0.5)``, so the border has the same width on both sides of each
        axis. This keyword is ignored if ``shape`` is `None`.

    rng : `None`, int, or `numpy.random.Generator`, optional
        The random number generator, or the seed used to create one. An
        int (e.g., ``rng=0``) seeds a new `numpy.random.Generator`, so
        the same int always gives the same results. If `None`, the
        generator is seeded with fresh entropy from the operating
        system, so the results differ every time. A
        `numpy.random.Generator` is used as is, so repeated calls
        continue its random stream. Any other input accepted by
        `numpy.random.default_rng` (e.g., a sequence of ints or a
        `numpy.random.SeedSequence`) is also allowed. Separate calls
        with the same integer ``rng`` draw the same random numbers, so
        their values are correlated. Use a different integer for each
        call, or input the same generator to all of them. If ``shape``
        is given, the positions are drawn first, followed by the
        parameters in ``params``.

    Returns
    -------
    table : `~astropy.table.QTable`
        A table containing the model parameters of the generated
        sources. The table will also contain an ``'id'`` column with
        unique source IDs and, if ``shape`` is given, ``'x'`` and
        ``'y'`` columns with the source positions in pixels.

    Raises
    ------
    TypeError
        If ``n_sources`` is not an integer, if ``shape`` is not an
        integer or a pair of integers, if ``border`` is not an integer
        or a pair of integers, if ``min_separation`` is not a real
        number, if ``params`` is not a dictionary or other mapping, if a
        ``params`` value is not a number, a list or array of numbers, or
        a distribution, if it is or returns a masked array or has units,
        if ``density`` is not an array, a model, or a function, or if
        its values are masked or are not real numbers.

    ValueError
        If ``n_sources`` is negative, if ``shape`` or ``border`` does
        not have one or two elements, if ``border`` leaves no room for
        sources within the given ``shape``, if a ``shape`` value is
        smaller than 1, if a ``border`` value is negative, if
        ``min_separation`` is negative or not finite, if a ``params``
        key is ``id`` (or, with ``shape``, is ``x`` or ``y``), if a
        ``params`` number is not finite, if an array or a distribution
        does not give one finite value for each source, if ``density``
        is given without ``shape``, if ``density`` is a model that is
        not two-dimensional, if the density values do not have the shape
        of the image, are negative or nonfinite, or are zero everywhere
        outside of the border, or if ``n_sources`` sources cannot be
        placed with the given ``min_separation``.

    Examples
    --------
    Make random positions and fluxes for 5 sources in a 100 x 100
    image:

    >>> from photutils.simulation import Uniform, make_sources
    >>> params = {'flux': Uniform(100, 500)}
    >>> sources = make_sources(5, shape=(100, 100), params=params,
    ...                        min_separation=3, border=10, rng=0)
    >>> for col in sources.colnames:
    ...     sources[col].info.format = '%.8g'  # for consistent table output
    >>> print(sources)
     id     x         y         flux
    --- --------- --------- ---------
      1 60.456935 72.467865 291.99517
      2 31.082937 28.649555 192.94917
      3 12.777882 79.618738 420.75223
      4 10.822211 14.185443 469.41206
      5 74.561619 36.389365 206.45211

    Draw several parameters:

    >>> params = {'flux': Uniform(100, 500),
    ...           'sigma': Uniform(1, 2),
    ...           'alpha': Uniform(0, 1)}
    >>> sources = make_sources(5, shape=(100, 100), params=params,
    ...                        min_separation=3, border=10, rng=0)
    >>> for col in sources.colnames:
    ...     sources[col].info.format = '%.5g'  # for consistent table output
    >>> print(sources)
     id   x      y     flux  sigma   alpha
    --- ------ ------ ------ ------ --------
      1 60.457 72.468    292 1.5389  0.61437
      2 31.083  28.65 192.95 1.4428 0.028365
      3 12.778 79.619 420.75  1.931  0.71922
      4 10.822 14.185 469.41 1.0405 0.015992
      5 74.562 36.389 206.45  1.732  0.75795

    Place the sources in a star cluster that has a Gaussian profile:

    >>> from astropy.modeling.models import Gaussian2D
    >>> params = {'flux': Uniform(100, 500)}
    >>> cluster = Gaussian2D(x_mean=60, y_mean=40, x_stddev=8, y_stddev=6)
    >>> sources = make_sources(5, shape=(100, 100), params=params,
    ...                        density=cluster, rng=0)
    >>> for col in sources.colnames:
    ...     sources[col].info.format = '%.8g'  # for consistent table output
    >>> print(sources)
     id     x         y         flux
    --- --------- --------- ---------
      1 62.106636 42.412756 170.26225
      2 67.043625 36.229497 445.27157
      3 48.315854 30.435072 316.58449
      4 64.357404 26.502739 219.88476
      5 68.229655 44.533586 269.07489

    Give each source a known flux at a random position:

    >>> sources = make_sources(3, shape=(100, 100),
    ...                        params={'flux': [100, 200, 400]}, rng=0)
    >>> for name in ('x', 'y'):
    ...     sources[name].info.format = '%.8g'  # for consistent table output
    >>> print(sources)
     id     x         y      flux
    --- --------- --------- -----
      1 63.196169 1.1527636 100.0
      2 26.478671 80.827024 200.0
      3 3.5973524 90.775558 400.0

    Without ``shape``, only the parameters are made. Positions from a
    catalog can then be added as columns:

    >>> sources = make_sources(
    ...     3, params={'flux': Uniform(100, 500)}, rng=0)
    >>> sources['x'] = [12.5, 40.1, 77.3]
    >>> sources['y'] = [30.2, 8.9, 64.0]
    >>> sources['flux'].info.format = '%.8g'  # for consistent table output
    >>> print(sources)
     id    flux    x    y
    --- --------- ---- ----
      1 354.78467 12.5 30.2
      2 207.91469 40.1  8.9
      3 116.38941 77.3 64.0
    """
    n_sources = validate_int(n_sources, 'n_sources', minimum=0)
    if density is not None and shape is None:
        msg = 'density requires shape'
        raise ValueError(msg)
    names = ('id',) if shape is None else ('id', 'x', 'y')
    params = _validate_params(params, names, n_sources)

    rng = np.random.default_rng(rng)
    sources = QTable()
    sources.meta.update(_get_meta())  # keep sources.meta type

    if shape is None:
        sources['id'] = np.arange(n_sources) + 1
    else:
        shape = as_pair('shape', shape, minimum=1)
        border = as_pair('border', border, minimum=0)
        validate_number(min_separation, 'min_separation', allow_zero=True)

        # Pixel edges are at half-integer coordinates
        xrange = (border[1] - 0.5, shape[1] - border[1] - 0.5)
        yrange = (border[0] - 0.5, shape[0] - border[0] - 0.5)
        if xrange[0] >= xrange[1] or yrange[0] >= yrange[1]:
            msg = 'border is too large for the given shape'
            raise ValueError(msg)

        if density is not None:
            density = make_density_image(density, shape)
        xycoords = make_random_xycoords(
            n_sources, xrange, yrange, min_separation=min_separation,
            density=density, rng=rng)
        x, y = np.transpose(xycoords)
        sources['id'] = np.arange(n_sources) + 1
        sources['x'] = x
        sources['y'] = y

    for name, value in params.items():
        if not _is_distribution(value):
            sources[name] = np.full(n_sources, value)
            continue
        values = validate_plain_array(_draw_samples(value, n_sources, rng),
                                      f'params[{name!r}] values')
        if values.shape != (n_sources,) or not np.all(np.isfinite(values)):
            noun = 'value' if n_sources == 1 else 'values'
            msg = f'params[{name!r}] must return {n_sources} finite {noun}'
            raise ValueError(msg)
        sources[name] = values

    return sources


def make_galaxy_sources(n_sources, *, shape=None, flux=None, density=None,
                        min_separation=0, border=0, rng=None):
    """
    Make a table of simulated galaxies with random positions, fluxes,
    sizes, and shapes.

    The galaxies have Sersic profiles whose parameters are typical of a
    deep extragalactic field:

    * By default, the fluxes follow a power law with an index of -2
      between 100 and 100,000 (see `~photutils.simulation.PowerLaw`).
      This is close to the observed number counts of faint galaxies in
      deep fields, whose number per magnitude grows by about a factor of
      2.5 for each fainter magnitude. Faint galaxies are therefore much
      more common than bright ones.

    * The half-light radii along the major axis are ``1.2 * (flux /
      median_flux)**0.3`` pixels, where ``median_flux`` is the median
      flux of the galaxies in the table. They have a log-normal scatter
      with a standard deviation of about 0.13 dex (0.3 in the natural
      logarithm, see `~photutils.simulation.LogNormal`). The sizes
      depend on the other galaxies in the table, so sizes from separate
      calls are not on the same scale unless the median fluxes are the
      same.

    * The Sersic index is 1 (an exponential disk) for about 80% of the
      galaxies and 4 (an elliptical galaxy) for the others.

    * The ellipticities are uniformly distributed between 0 and 0.8, and
      the orientations are uniformly distributed between 0 and 180
      degrees.

    The parameters do not include a PSF. To render the galaxies, input
    the table to `make_image` with a `SersicSource` model and the PSF
    model, or use `make_galaxy_image` to make the table and the image in
    one call. The table can be edited first to change the galaxies. For
    example, ``sources['r_eff'] *= 2`` makes them twice as large, and
    ``sources['n'] = 1`` makes all of them exponential disks.

    Parameters
    ----------
    n_sources : int
        The number of galaxies.

    shape : 2-tuple of int, int, or `None`, optional
        The (ny, nx) shape of the image in which random galaxy
        positions are made. If a single integer is provided, it is used
        for both dimensions. If `None`, no positions are made, so
        the galaxies can be placed at positions from a catalog or from
        another source. The ``min_separation`` and ``border`` keywords
        are then ignored, and ``density`` must be `None`.

    flux : float, 1D array_like, distribution, or `None`, optional
        The distribution of the galaxy fluxes, a number if all of the
        fluxes are the same, or a list or array with the flux of each
        galaxy (see the ``params`` keyword of `make_sources`). The
        fluxes must be positive. The galaxy sizes depend only on the
        relative fluxes, so any flux units can be used. If `None`, the
        fluxes are drawn from ``PowerLaw(100, 1e5, index=-2)``.

    density : 2D `~numpy.ndarray`, 2D `~astropy.modeling.Model`, \
            callable, or `None`, optional
        The relative density of the galaxies, which sets where they are
        placed, e.g., for a cluster of galaxies (see `make_sources`). If
        `None`, the galaxies are uniformly distributed.

    min_separation : float, optional
        The minimum separation in pixels between the centers of two
        galaxies (see `make_sources`). If 0, galaxies can overlap by
        chance.

    border : tuple of 2 int or int, optional
        The (ny, nx) width in pixels of the border along the image edges
        where no galaxy centers are placed (see `make_sources`).

    rng : `None`, int, or `numpy.random.Generator`, optional
        The random number generator, or the seed used to create one.
        An int (e.g., ``rng=0``) seeds a new `numpy.random.Generator`,
        so the same int always gives the same results. If `None`,
        the generator is seeded with fresh entropy from the
        operating system, so the results differ every time. A
        `numpy.random.Generator` is used as is, so repeated calls
        continue its random stream. Any other input accepted by
        `numpy.random.default_rng` (e.g., a sequence of ints or a
        `numpy.random.SeedSequence`) is also allowed.

    Returns
    -------
    sources : `~astropy.table.QTable`
        A table of the galaxies with ``'id'``, ``'flux'``, ``'r_eff'``,
        ``'n'``, ``'ellip'``, and ``'theta'`` columns, and with ``'x'``
        and ``'y'`` columns after ``'id'`` if ``shape`` is given. The
        columns after the positions are the parameters of
        `SersicSource`.

    Raises
    ------
    TypeError
        If any input has an invalid type (see `make_sources`).

    ValueError
        If any flux is not positive, or if any input has an invalid
        value (see `make_sources`).

    See Also
    --------
    make_galaxy_image, make_sources, make_image

    Examples
    --------
    Make 3 galaxies without positions:

    >>> from photutils.simulation import make_galaxy_sources
    >>> sources = make_galaxy_sources(3, rng=0)
    >>> print(sources.colnames)
    ['id', 'flux', 'r_eff', 'n', 'ellip', 'theta']

    With ``shape``, the table also has random positions:

    >>> sources = make_galaxy_sources(3, shape=(100, 200), rng=0)
    >>> print(sources.colnames)
    ['id', 'x', 'y', 'flux', 'r_eff', 'n', 'ellip', 'theta']
    """
    if flux is None:
        flux = PowerLaw(100, 1e5, index=-2.0)
    # The size scatter is 0.3 in the natural logarithm
    params = {'flux': flux,
              'r_eff': LogNormal(1.2, 0.3 / np.log(10)),
              'n': Uniform(0, 1),
              'ellip': Uniform(0, 0.8),
              'theta': Uniform(0, 180)}
    sources = make_sources(n_sources, shape=shape, params=params,
                           density=density, min_separation=min_separation,
                           border=border, rng=rng)

    if n_sources > 0:
        if np.any(sources['flux'] <= 0):
            msg = 'The galaxy fluxes must be positive'
            raise ValueError(msg)
        relative_flux = sources['flux'] / np.median(sources['flux'])
        sources['r_eff'] *= relative_flux**0.3
        sources['n'] = np.where(sources['n'] < 0.2, 4.0, 1.0)

    return sources


def _get_flux_name(model):
    """
    Get the name of the parameter that a ``'flux'`` column or key is
    used for if the model has no ``flux`` parameter.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    Returns
    -------
    flux_name : str or `None`
        The ``flux_name`` attribute of ``model``, or `None` if the model
        has a ``flux`` parameter or if the attribute is not the name of
        a parameter.
    """
    flux_name = getattr(model, 'flux_name', None)
    if 'flux' in model.param_names or flux_name not in model.param_names:
        return None
    return flux_name


def _get_position_names(model, x_name, y_name):
    """
    Get the names of the model position parameters.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    x_name, y_name : str or `None`
        The input names. If `None`, the ``x_name`` or ``y_name``
        attribute of ``model`` is used if it has one, and otherwise the
        names used by the astropy and Photutils models.

    Returns
    -------
    x_name, y_name : str
        The names of the position parameters.

    Raises
    ------
    ValueError
        If the two names are the same, if a name is not a parameter name
        of ``model``, or if the names are not given and cannot be
        determined.
    """
    names = []
    for axis, name in (('x', x_name), ('y', y_name)):
        if name is None:
            name = getattr(model, f'{axis}_name', None)
        if name is None:
            defaults = (f'{axis}_0', f'{axis}_mean')
            name = next((default for default in defaults
                         if default in model.param_names), None)
            if name is None:
                msg = (f'model has no parameter named {defaults[0]} or '
                       f'{defaults[1]}. Use {axis}_name to input the name of '
                       f'its {axis} position parameter. Its parameters are '
                       f'{model.param_names}.')
                raise ValueError(msg)
        names.append(name)

    if names[0] == names[1]:
        msg = 'x_name and y_name must be different'
        raise ValueError(msg)
    for axis, name in zip('xy', names, strict=True):
        if name not in model.param_names:
            msg = (f'{axis}_name={name!r} is not a parameter of model, whose '
                   f'parameters are {model.param_names}')
            raise ValueError(msg)
    return tuple(names)


def _map_position_columns(colnames, x_name, y_name, *, column_map=None,
                          required=True):
    """
    Map the model position parameters to table columns.

    Parameters
    ----------
    colnames : list of str
        The column names of the table.

    x_name, y_name : str
        The names of the model position parameters.

    column_map : dict or `None`, optional
        A dictionary that maps model parameter names to column names.
        The position parameters in it are skipped.

    required : bool, optional
        Whether the table must have a column for each position.

    Returns
    -------
    position_map : dict
        A dictionary that maps the position parameter names to column
        names, which are ``'x'`` and ``'y'`` or the names of the
        parameters.

    Raises
    ------
    ValueError
        If the table has two columns for a position, or if it has no
        column for a position and ``required`` is `True`.
    """
    position_map = {}
    for axis, name in (('x', x_name), ('y', y_name)):
        if column_map is not None and name in column_map:
            continue
        matches = [colname for colname in dict.fromkeys((axis, name))
                   if colname in colnames]
        if len(matches) == 0:
            if not required:
                continue
            msg = (f'sources must have a column named {axis!r} or '
                   f'{name!r} for the {axis} positions')
            raise ValueError(msg)
        if len(matches) == 2:
            msg = (f'sources has both {axis!r} and {name!r} columns. '
                   f'Remove one of them or use column_map to select the '
                   f'column for the {axis} positions.')
            raise ValueError(msg)
        position_map[name] = matches[0]
    return position_map


def _make_column_map(model, colnames, column_map, *, position_names=None,
                     positions_required=True):
    """
    Map the model parameters to the columns of a table of sources.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    colnames : list of str
        The column names of the table.

    column_map : dict or `None`
        The input mapping of model parameter names to column names,
        which takes precedence over the matching column names.

    position_names : tuple of 2 str or `None`, optional
        The names of the model x and y position parameters. If `None`,
        the ``'x'`` and ``'y'`` columns are not used.

    positions_required : bool, optional
        Whether the table must have a column for each position. This
        keyword is ignored if ``position_names`` is `None`.

    Returns
    -------
    column_map : dict
        A dictionary that maps the names of the model parameters that
        are set by the table to column names.

    Raises
    ------
    TypeError
        If ``column_map`` is not a dictionary or other mapping.

    ValueError
        If a key is not a model parameter name, if a column is not in
        the table, or if the position columns are missing or ambiguous.
    """
    if column_map is None:
        column_map = {}
    elif not isinstance(column_map, Mapping):
        msg = 'column_map must be a dict'
        raise TypeError(msg)

    # By default, use the model parameter names as the column names
    # if they are in the table
    result = {name: name for name in model.param_names if name in colnames}

    # Map a 'flux' column to the flux parameter of a model that has
    # another name for it
    flux_name = _get_flux_name(model)
    if flux_name is not None and 'flux' in colnames:
        result.setdefault(flux_name, 'flux')

    if position_names is not None:
        result.update(_map_position_columns(colnames, *position_names,
                                            column_map=column_map,
                                            required=positions_required))

    # The input column_map takes precedence over the matching column
    # names
    result.update(column_map)

    for key, value in result.items():
        if key not in model.param_names:
            msg = f'key "{key}" not in model parameter names'
            raise ValueError(msg)
        if value not in colnames:
            msg = f'value "{value}" not in sources column names'
            raise ValueError(msg)

    return result


def _validate_column_units(model, sources, column_map, *, other_names=()):
    """
    Validate the units of the table columns used for the sources.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    sources : `~astropy.table.Table`
        The table of sources.

    column_map : dict
        A dictionary that maps the names of the model parameters that
        are set by the table to column names.

    other_names : iterable of str, optional
        The names of other columns used for the sources, which are not
        model parameters.

    Raises
    ------
    ValueError
        If a column has units and ``sources`` is not a
        `~astropy.table.QTable`, if a column has units that cannot be
        converted to those of its model parameter, or if a column has no
        units and its model parameter has units.
    """
    # The rows of a plain Table do not keep the units of its columns
    for colname in (*column_map.values(), *other_names):
        column = sources[colname]
        if (getattr(column, 'unit', None) is not None
                and not isinstance(column, u.Quantity)):
            msg = 'sources must be a QTable when its columns have units'
            raise ValueError(msg)

    for param_name, colname in column_map.items():
        param_unit = getattr(model, param_name).unit
        if param_unit is None:
            continue
        column_unit = getattr(sources[colname], 'unit', None)
        if column_unit is None:
            msg = (f'sources column {colname!r} must have units because the '
                   f'{param_name!r} parameter of model has units')
            raise ValueError(msg)
        if not column_unit.is_equivalent(param_unit):
            msg = (f'sources column {colname!r} has units of '
                   f'{column_unit}, which cannot be converted to the '
                   f'units ({param_unit}) of the {param_name!r} parameter '
                   'of model')
            raise ValueError(msg)


def _validate_params(params, reserved, n_sources):
    """
    Validate the ``params`` input of `make_sources`.

    Parameters
    ----------
    params : dict or `None`
        A dictionary that maps parameter names to numbers, arrays, or
        distributions.

    reserved : tuple of str
        The names of the ID and position columns, which cannot be
        keys.

    n_sources : int
        The number of sources.

    Returns
    -------
    params : dict
        A dictionary whose numbers and arrays are converted to `float`.
        It is empty if the input is `None`.

    Raises
    ------
    TypeError
        If ``params`` is not a dictionary or other mapping or if a value
        is not a number, a list or array of numbers, or a distribution.

    ValueError
        If a key is in ``reserved``, if a number is not finite, or if an
        array does not have one finite value for each source.
    """
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        msg = 'params must be a dict'
        raise TypeError(msg)
    result = {}
    for name, value in params.items():
        if name in reserved:
            msg = (f'params cannot contain {name!r} because it is the name '
                   'of the ID or a position column')
            raise ValueError(msg)
        if not _is_distribution(value):
            value = _validate_param_values(value, f'params[{name!r}]',
                                           n_sources)
        result[name] = value
    return result


def _validate_param_values(value, name, n_sources):
    """
    Validate a number or an array of numbers in ``params``.

    Parameters
    ----------
    value : float or 1D array_like
        The number, or the values of the sources.

    name : str
        The name of the value used in the error messages.

    n_sources : int
        The number of sources.

    Returns
    -------
    value : float or 1D `~numpy.ndarray`
        The input converted to `float`.

    Raises
    ------
    TypeError
        If ``value`` is not a real number or a list or array of real
        numbers, if it is a masked array, or if it has units.

    ValueError
        If ``value`` is not finite or if it is an array that does not
        have one value for each source.
    """
    msg = (f'{name} must be a number or a list or array of numbers without '
           'units, or a distribution with a sample or rvs method, e.g., '
           'Uniform(lower, upper) for a uniform range')

    # A tuple is rejected because it is likely meant as a (lower, upper)
    # range, as in the deprecated photutils.datasets functions
    if (isinstance(value, tuple)
            or getattr(value, 'unit', None) is not None):
        raise TypeError(msg)

    if np.ndim(value) == 0:
        try:
            return validate_real(value, name)
        except TypeError as exc:
            raise TypeError(msg) from exc

    values = validate_plain_array(value, name)
    if values.shape != (n_sources,):
        msg = (f'{name} must be a 1D array with one value for each of the '
               f'{n_sources} sources, but it has shape {values.shape}. For '
               'a uniform range, use Uniform(lower, upper).')
        raise ValueError(msg)
    if not np.all(np.isfinite(values)):
        msg = f'{name} must contain only finite values'
        raise ValueError(msg)
    return values.astype(float)


def make_source_models(model, sources, *, x_name=None, y_name=None,
                       column_map=None):
    """
    Make a list of source models from a table of model parameters.

    Parameters
    ----------
    model : `astropy.modeling.Model` instance
        The model to copy for each row of ``sources``. The
        parameters of each copy are set from the table. The input
        ``model`` is not modified.

    sources : `~astropy.table.Table`
        A table containing the model parameters for each source. Each
        row of the table corresponds to a different model whose
        parameters are defined by the column names. The x and y
        positions can be in columns named ``'x'`` and ``'y'`` or in
        columns with the names of the model position parameters (e.g.,
        ``'x_0'`` and ``'y_0'``), but not both. Model parameters not
        defined in the table keep the values of the input ``model``.
        Columns whose names do not match a model parameter name are
        ignored unless they are mapped to a model parameter by
        ``column_map``, except that a ``'flux'`` column is used for the
        parameter named by the ``flux_name`` attribute of ``model`` if
        ``model`` has no ``flux`` parameter and the table has no column
        with that name. At least one column must be used for a parameter
        of ``model``. To attach units to model parameters, ``sources``
        must be input as a `~astropy.table.QTable`. A column named
        ``'name'`` can also be included in the table to assign a name to
        each model.

    x_name, y_name : str or `None`, optional
        The names of the ``model`` parameters for the x and y positions
        of the source. They are used only for the ``'x'`` and ``'y'``
        columns. If `None`, the ``x_name`` and ``y_name`` attributes of
        ``model`` are used if it has them, and otherwise ``'x_0'`` and
        ``'y_0'`` or ``'x_mean'`` and ``'y_mean'``.

    column_map : dict-like or `None`, optional
        A dictionary that maps the names of the model parameters to the
        names of the columns in ``sources``, for columns that have other
        names than the parameters. For example, use ``column_map={'x_0':
        'x_fit', 'y_0': 'y_fit', 'flux': 'flux_fit'}`` to make models
        from a table of PSF photometry results. It takes precedence over
        the columns that match by name.

    Returns
    -------
    models : list of `astropy.modeling.Model`
        A list of models created from the input table of model
        parameters.

    Raises
    ------
    TypeError
        If ``model`` is not an `astropy.modeling.Model` instance, if
        ``sources`` is not an `~astropy.table.Table`, or if
        ``column_map`` is not a dictionary or other mapping.

    ValueError
        If no column in ``sources`` is used for a parameter of
        ``model``, if a ``column_map`` key is not a model parameter name
        or its value is not a column in ``sources``, if ``sources`` has
        two columns for the same position, if it has an ``'x'`` or
        ``'y'`` column and the model position parameters are not known,
        if a column that is used for a parameter has masked values, if
        it has units and ``sources`` is not a `~astropy.table.QTable`,
        if it has units that cannot be converted to the units of the
        parameter of ``model``, or if it has no units and the parameter
        of ``model`` has units.

    Examples
    --------
    >>> from astropy.table import QTable
    >>> from photutils.simulation import make_source_models
    >>> from photutils.psf import CircularGaussianPSF
    >>> tbl = QTable()
    >>> tbl['x_0'] = [1, 2, 3]
    >>> tbl['y_0'] = [4, 5, 6]
    >>> tbl['flux'] = [100, 200, 300]
    >>> model = CircularGaussianPSF()
    >>> models = make_source_models(model, tbl)
    >>> models
    [<CircularGaussianPSF(flux=100., x_0=1., y_0=4., fwhm=1.)>,
     <CircularGaussianPSF(flux=200., x_0=2., y_0=5., fwhm=1.)>,
     <CircularGaussianPSF(flux=300., x_0=3., y_0=6., fwhm=1.)>]
    """
    if not isinstance(model, Model):
        msg = 'model must be a Model instance'
        raise TypeError(msg)
    if not isinstance(sources, Table):
        msg = 'sources must be an astropy Table'
        raise TypeError(msg)

    # Map the model parameter names to the column names
    colnames = sources.colnames
    position_names = None
    if 'x' in colnames or 'y' in colnames:
        position_names = _get_position_names(model, x_name, y_name)
    column_map = _make_column_map(model, colnames, column_map,
                                  position_names=position_names,
                                  positions_required=False)
    if not column_map:
        msg = 'No matching model parameter names found in sources'
        raise ValueError(msg)

    for colname in column_map.values():
        if np.any(getattr(sources[colname], 'mask', False)):
            msg = f'sources column {colname!r} has masked values'
            raise ValueError(msg)
    _validate_column_units(model, sources, column_map)

    if 'name' in colnames:
        column_map['name'] = 'name'
    models = []
    for row in sources:
        new_model = model.copy()
        for param_name, colname in column_map.items():
            setattr(new_model, param_name, row[colname])
        models.append(new_model)

    return models
