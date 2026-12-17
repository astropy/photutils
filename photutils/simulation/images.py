# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for making simulated images from astropy models.
"""

import warnings
from collections.abc import Mapping

import astropy.units as u
import numpy as np
from astropy.modeling import Model
from astropy.nddata import NoOverlapError
from astropy.table import Table
from astropy.utils.exceptions import AstropyUserWarning

from photutils.simulation._render import PSFConvolver, integrate_pixels
from photutils.simulation.models import SersicSource
from photutils.simulation.sources import (_get_flux_name, _get_position_names,
                                          _map_position_columns,
                                          make_galaxy_sources, make_sources)
from photutils.utils._misc import split_masked_array
from photutils.utils._overlap import overlap_slices
from photutils.utils._progress_bars import add_progress_bar
from photutils.utils._validation import as_pair, validate_bool, validate_int

__all__ = [
    'make_galaxy_image',
    'make_image',
    'make_random_image',
]


def make_image(shape, model, sources, *, psf_model=None, oversample=None,
               model_shape=None, x_name=None, y_name=None, params_map=None,
               progress_bar=False):
    """
    Make a 2D image containing sources generated from a user-specified
    astropy 2D model.

    The model parameters for each source are taken from the input
    ``sources`` table. The source positions are the ``'x'`` and ``'y'``
    columns, and the other columns are matched to the model parameters
    by name. However, the user can specify a different mapping between
    model parameter names and column names using the ``params_map``
    keyword.

    By default, each source is rendered by evaluating the model at the
    center of each pixel. The value of the model at a position must then
    be the flux in a pixel centered at that position, as for the
    analytic models whose names end in ``PRF`` and for an image-based
    model made from an ePSF (see :ref:`psf-terminology`). Use these
    models to render stars.

    Other models, such as the profile of a galaxy, can be integrated
    over the pixels (see ``oversample``) or convolved with a PSF model
    (see ``psf_model``). A `~photutils.simulation.SersicSource` is
    always integrated over the pixels.

    Parameters
    ----------
    shape : 2-tuple of int or int
        The shape of the output image. If a single integer is provided,
        it will be used for both dimensions.

    model : 2D `astropy.modeling.Model`
        The 2D model to be used to render the sources. The model must
        be two-dimensional, meaning that it accepts 2 inputs (i.e.,
        (x, y)) and has 1 output. The model must have parameters for
        the x and y positions of the sources. If they have other names
        than those of the astropy and Photutils models, the names can be
        specified using the ``x_name`` and ``y_name`` keywords.

    sources : `~astropy.table.Table`
        A table containing the model parameters for each source. Each
        row of the table corresponds to a source whose model parameters
        are defined by the column names, which must match the model
        parameter names. The x and y positions of the sources must be in
        columns named ``'x'`` and ``'y'`` or in columns with the names
        of the model position parameters (e.g., ``'x_0'`` and
        ``'y_0'``), but not both. Model parameters not defined in the
        table or ``params_map`` keep the values of the input ``model``.
        To attach units to model parameters, ``sources`` must be input
        as a `~astropy.table.QTable`. The positions are in pixels and
        must not have units. Rows that contain any nonfinite or masked
        model parameters will be skipped.

        If the table contains a column named ``'model_shape'``, then
        the values in that column will be used to override the
        ``model_shape`` keyword and model ``bounding_box`` for each
        source. This can be used to render each source with a different
        shape.

        If the table contains a column named ``'local_bkg'``, then the
        per-pixel local background values in that column will be added
        to each model source over the region defined by its
        ``model_shape``. It cannot be used with ``psf_model``. Where the
        ``model_shape`` regions of sources overlap, the mean of their
        local backgrounds is added (see Notes below). A source with a
        nonfinite or masked ``'local_bkg'`` value is rendered without a
        local background, and that value is left out of the mean. The
        ``'local_bkg'`` column must have the same flux units as the
        output image (e.g., if the input ``model`` has 'amplitude' or
        'flux' parameters with units). Including ``'local_bkg'`` should
        be used with care, especially in crowded fields where the
        ``model_shape`` of sources overlap (see Notes below).

        If ``model`` has no ``flux`` parameter, then a column named
        ``'flux'`` is used for the parameter named by the ``flux_name``
        attribute of ``model``, unless the table also has a column with
        that name.

        Except for the ``'model_shape'`` and ``'local_bkg'`` columns,
        columns whose names do not match a model parameter name are
        ignored unless they are mapped to a model parameter by
        ``params_map``.

    psf_model : 2D `astropy.modeling.Model` or `None`, optional
        The PSF model that the sources are convolved with. It must
        already be integrated over the pixels. It can be an ePSF
        (`~photutils.psf.ImagePSF` or `~photutils.psf.GriddedPSFModel`)
        or an analytic model whose name ends in ``PRF``. It must have a
        bounding box, and parameters named ``x_0``, ``y_0``, and
        ``flux`` or ``x_name``, ``y_name``, and ``flux_name`` attributes
        that name them. Its position and flux are not used. A model that
        varies across the image is evaluated at the position of each
        source. If `None`, the sources are not convolved. To render
        stars, input the PSF model as ``model`` instead.

    oversample : int or `None`, optional
        The number of samples of ``model`` along each axis of each
        pixel. Near the center of each source, the model is integrated
        accurately for any value. With ``psf_model``, the samples are
        convolved with the PSF, and the largest pixel errors for a
        Sersic profile are typically less than 1% of the peak value for
        ``oversample=5``. They decrease as the inverse square of
        ``oversample``. The computation time increases as its square. If
        `None`, 5 is used for a `~photutils.simulation.SersicSource` or
        if ``psf_model`` is input. Otherwise, the model is evaluated
        only at the center of each pixel.

    model_shape : 2-tuple of int, int, or `None`, optional
        The shape around the (x, y) center of each source that will be
        used to evaluate the ``model``, before any convolution with
        ``psf_model``. If ``model_shape`` is a scalar integer, then a
        square shape of size ``model_shape`` will be used. If `None`,
        then the bounding box of the model will be used. If the bounding
        box is not centered on the source position (e.g., a
        `photutils.psf.ImagePSF` with an ``origin`` that is not its
        center), then the shape is made large enough to include all of
        it. If the model does not have a ``bounding_box`` attribute,
        then either this keyword or a ``'model_shape'`` column in
        ``sources`` must be specified. If specified, this keyword
        overrides the model ``bounding_box`` attribute. To use a
        different shape for each source, include a column named
        ``'model_shape'`` in the ``sources``. For that case, this
        keyword is ignored.

    x_name : str or `None`, optional
        The name of the ``model`` parameter that corresponds to the x
        position of the sources. If `None`, the ``x_name`` attribute of
        ``model`` is used if it has one, and otherwise ``'x_0'`` or
        ``'x_mean'``.

    y_name : str or `None`, optional
        The name of the ``model`` parameter that corresponds to the y
        position of the sources. If `None`, the ``y_name`` attribute of
        ``model`` is used if it has one, and otherwise ``'y_0'`` or
        ``'y_mean'``.

    params_map : dict-like or None, optional
        A dictionary mapping the model parameter names to the column
        names in the input ``sources``. The dictionary keys are the
        model parameter names and the values are the column names in the
        input ``sources``. This can be used to map column names to model
        parameter names that are different. For example, if the input
        column name is 'flux_f200w' and the model parameter name is
        'flux', then use ``params_map={'flux': 'flux_f200w'}``. This
        dictionary may also be used to map the model x and y parameters
        to columns with other names (e.g., ``params_map={'x_0': 'x_fit',
        'y_0': 'y_fit'}``).

    progress_bar : bool, optional
        Whether to display a progress bar while adding the sources
        to the image. The progress bar requires that the `tqdm
        <https://tqdm.github.io/>`_ optional dependency be installed.

    Returns
    -------
    array : 2D `~numpy.ndarray` or `~astropy.units.Quantity`
        The rendered image containing the model sources. The image is
        a `~astropy.units.Quantity` if the model output has units
        (e.g., if ``sources`` is a `~astropy.table.QTable` with a
        flux column that has units).

    Raises
    ------
    TypeError
        If ``model`` is not an `astropy.modeling.Model` instance, if
        ``shape``, ``model_shape``, or a ``'model_shape'`` column value
        is not an integer or a pair of integers, if ``oversample`` is
        not an integer, if ``psf_model`` is not an
        `astropy.modeling.Model` instance or is not integrated over the
        pixels, if ``psf_model`` is input and ``model`` is already
        integrated over the pixels, if ``progress_bar`` is not a bool,
        if ``sources`` is not an `~astropy.table.Table`, or if
        ``params_map`` is not a dictionary or other mapping.

    ValueError
        If ``model`` does not have 2 inputs and 1 output, if ``x_name``
        or ``y_name`` is not a parameter name of ``model``, if a
        ``params_map`` key is not a model parameter name, if a required
        column is not in ``sources``, if ``sources`` has two columns for
        the same position, if the model has no ``bounding_box``
        attribute and no model shape is specified, if the
        ``'local_bkg'`` column does not have the same flux units as the
        output image, if ``shape``, ``model_shape``, or a
        ``'model_shape'`` column value does not have one or two
        elements, if a ``shape`` or model shape value is smaller than 1,
        if ``oversample`` is not positive, if the position and flux
        parameters or the bounding box of ``psf_model`` cannot be found,
        if ``psf_model`` is input and ``sources`` has a ``'local_bkg'``
        column, if ``x_name`` and ``y_name`` are the same, if the source
        positions have units, if a ``sources`` column has units and
        ``sources`` is not a `~astropy.table.QTable`, if a ``sources``
        column has units that cannot be converted to the units of its
        model parameter, or if a ``sources`` column has no units and its
        model parameter has units.

    Warns
    -----
    `~astropy.utils.exceptions.AstropyUserWarning`
        If any sources are skipped because their bounding boxes do not
        have a positive size (e.g., because of a negative width).

    RuntimeWarning
        Issued by `astropy.modeling` for each bounding box with a
        negative size, before the source is skipped. If warnings are
        turned into errors, this warning is raised as an error, and the
        sources are not skipped.

    Notes
    -----
    The local background value around each source is optionally included
    using the ``'local_bkg'`` column in the input ``sources``. This
    local background is added to each source over its ``model_shape``
    region. In regions where the ``model_shape`` of sources overlap,
    the mean of the local backgrounds of the overlapping sources is
    added. The output image has no background outside of the
    ``model_shape`` regions, and the background is discontinuous where
    the local backgrounds of neighboring sources differ. This is not
    an issue if the sources are well-separated, but for crowded fields,
    this option should be used with care.

    Examples
    --------
    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        from astropy.modeling.models import Moffat2D
        from photutils.simulation import Uniform, make_image, make_sources

        model = Moffat2D()
        n_sources = 25
        shape = (100, 100)
        params = {'amplitude': Uniform(100, 200),
                  'gamma': Uniform(1, 2),
                  'alpha': Uniform(2.5, 4)}
        sources = make_sources(n_sources, shape=shape, params=params,
                               rng=0)

        model_shape = (15, 15)
        data = make_image(shape, model, sources, model_shape=model_shape)

        fig, ax = plt.subplots()
        ax.imshow(data, origin='lower')
        fig.tight_layout()

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        import numpy as np
        from astropy.modeling.models import Gaussian2D
        from photutils.simulation import Uniform, make_image, make_sources

        model = Gaussian2D()
        shape = (500, 500)
        n_sources = 100
        params = {'amplitude': Uniform(100, 500),
                  'x_stddev': Uniform(1, 3),
                  'y_stddev': Uniform(1, 3),
                  'theta': Uniform(0, np.pi)}
        sources = make_sources(n_sources, shape=shape, params=params,
                               min_separation=25, rng=0)
        model_shape = (25, 25)
        data = make_image(shape, model, sources, model_shape=model_shape)

        fig, ax = plt.subplots()
        ax.imshow(data, origin='lower')
        fig.tight_layout()
    """
    shape = as_pair('shape', shape, minimum=1)
    progress_bar = validate_bool(progress_bar, 'progress_bar')

    if not isinstance(model, Model):
        msg = 'model must be a Model instance'
        raise TypeError(msg)
    if model.n_inputs != 2 or model.n_outputs != 1:
        msg = 'model must be a 2D model'
        raise ValueError(msg)
    if not isinstance(sources, Table):
        msg = 'sources must be an astropy Table'
        raise TypeError(msg)
    if oversample is not None:
        oversample = validate_int(oversample, 'oversample')
    elif psf_model is not None or isinstance(model, SersicSource):
        oversample = 5

    x_name, y_name = _get_position_names(model, x_name, y_name)
    params_map = _make_params_map(model, sources, x_name, y_name, params_map)

    if model_shape is not None:
        model_shape = as_pair('model_shape', model_shape, minimum=1)

    variable_shape = False
    if 'model_shape' in sources.colnames:
        model_shape = np.array([as_pair('model_shape', mshape,
                                        minimum=1)
                                for mshape in sources['model_shape']])
        variable_shape = True

    if model_shape is None:
        try:
            _ = model.bounding_box
        except NotImplementedError as exc:
            msg = ('model_shape must be specified if the model does not '
                   'have a bounding_box attribute')
            raise ValueError(msg) from exc
        bbox_moves = _bbox_moves_with_source(model, x_name, y_name)

    has_local_bkg = 'local_bkg' in sources.colnames
    convolver = None
    if psf_model is not None:
        if has_local_bkg:
            msg = ("sources cannot have a 'local_bkg' column if psf_model is "
                   'input')
            raise ValueError(msg)
        convolver = _make_psf_convolver(model, psf_model, shape, oversample)
    if has_local_bkg:
        local_bkg = sources['local_bkg']
        # A masked local background is handled like a nonfinite one
        local_bkg, bkg_mask = split_masked_array(local_bkg, None)
        bkg_finite = np.isfinite(local_bkg)
        if bkg_mask is not None:
            bkg_finite &= ~bkg_mask

    # Copy the input model to leave it unchanged
    model = model.copy()

    image = np.zeros(shape, dtype=float)

    # Determine the output image units, if any, by evaluating the model
    # with unit scalars derived from the mapped table columns. Unmapped
    # model parameters keep their default values (and units). This is
    # done up front so that the output units do not depend on whether
    # any sources are actually rendered (e.g., a zero-row table or
    # sources that do not overlap the image).
    for key, param in params_map.items():
        unit = getattr(sources[param], 'unit', None)
        try:
            setattr(model, key, 1 if unit is None else 1 * unit)
        except u.UnitsError as exc:
            msg = (f'sources column {param!r} must have units because '
                   f'the {key!r} parameter of model has units')
            raise ValueError(msg) from exc
    # Only the units of the result are used. Setting the parameters to
    # 1 can give invalid values for some models (e.g., an ellipticity of
    # 1), so floating-point warnings are ignored here.
    with np.errstate(all='ignore'):
        result = model(0, 0)
    unit = None
    if isinstance(result, u.Quantity):
        unit = result.unit
        image <<= unit

    if has_local_bkg:
        # The sum of the local backgrounds of the sources whose
        # model_shape regions contain each pixel, and the number of
        # those sources
        bkg_sum = np.zeros_like(image)
        n_bkg_sources = np.zeros(shape, dtype=np.int32)

    if progress_bar:
        desc = 'Add model sources'
        sources = add_progress_bar(sources, desc=desc)

    skipped_rows = []
    for i, source in enumerate(sources):
        params = {key: source[param] for key, param in params_map.items()}

        # Skip sources that have any nonfinite parameter
        if not all(np.isfinite(value) for value in params.values()):
            continue

        for key, value in params.items():
            setattr(model, key, value)

        # This assumes that if the user also uses sources to
        # override the (x/y)_name mapping that the x_name and y_name
        # values are correct (i.e., the mapping keys include x_name and
        # y_name). There is no good way to check/enforce this.
        x0 = getattr(model, x_name).value
        y0 = getattr(model, y_name).value

        if variable_shape:
            mod_shape = model_shape[i]
        elif model_shape is None:
            # The bounding box size generally depends on model
            # parameters, so needs to be calculated for each source
            mod_shape = _model_shape_from_bbox(
                model, position=(y0, x0) if bbox_moves else None)
            if min(mod_shape) < 1:
                skipped_rows.append(i)
                continue
        else:
            mod_shape = model_shape

        slc_lg, subimg = _render_source(model, (x0, y0), mod_shape, shape,
                                        oversample=oversample,
                                        convolver=convolver)
        if slc_lg is None:
            continue
        if unit is not None and not isinstance(subimg, u.Quantity):
            subimg <<= unit
        image[slc_lg] += subimg

        # A nonfinite local background is not added and is left out of
        # the mean
        if has_local_bkg and bkg_finite[i]:
            try:
                bkg_sum[slc_lg] += local_bkg[i]
            except u.UnitsError as exc:
                msg = ('The local_bkg column must have the same flux units '
                       'as the output image')
                raise ValueError(msg) from exc
            n_bkg_sources[slc_lg] += 1

    if skipped_rows:
        rows = ', '.join(str(row) for row in skipped_rows[:10])
        if len(skipped_rows) > 10:
            rows += ', ...'
        msg = (f'Skipped the sources in table rows [{rows}] '
               f'({len(skipped_rows)} in total) because their bounding '
               'boxes do not have a positive size (e.g., because of a '
               'negative width).')
        warnings.warn(msg, AstropyUserWarning)

    if has_local_bkg:
        # Add the mean local background of the sources at each pixel.
        # The operations are in place to avoid image-sized temporary
        # arrays.
        np.maximum(n_bkg_sources, 1, out=n_bkg_sources)
        bkg_sum /= n_bkg_sources
        image += bkg_sum

    return image


def make_random_image(shape, model, n_sources, *, params=None,
                      density=None, x_name=None, y_name=None,
                      model_shape=None, min_separation=0,
                      border=None, rng=None, progress_bar=False):
    """
    Make an image of randomly placed model sources and a table of their
    parameters.

    The source positions are drawn with `make_sources`, which keeps the
    centers outside of the ``border`` border and, if ``min_separation``
    is given, at least that far apart. They are uniformly distributed
    unless ``density`` is given. The other parameters are set by
    ``params``. The sources are then rendered with `make_image`. This
    function is a convenience for the common combination of these two
    functions.

    Parameters
    ----------
    shape : 2-tuple of int or int
        The (ny, nx) shape of the output image. If a single integer is
        provided, it is used for both dimensions.

    model : 2D `astropy.modeling.Model`
        The model of a single source. The model must be two-dimensional,
        meaning that it accepts 2 inputs (i.e., (x, y)) and has 1
        output, and it must have parameters for the x and y positions of
        the source (see ``x_name`` and ``y_name``). Parameters that are
        not in ``params`` keep the values of the input ``model`` for
        every source.

        The sources are rendered with the default keywords of
        `make_image`. Unless the model is a `SersicSource`, its value at
        a position must therefore be the flux in a pixel centered at
        that position, as for the analytic models whose names end in
        ``PRF`` and for an image-based model made from an ePSF (see
        :ref:`psf-terminology`).

    n_sources : int
        The number of sources to generate. If ``min_separation`` is too
        large for all of them to be placed, an error is raised.

    params : dict-like or `None`, optional
        A dictionary that maps model parameter names to numbers, which
        are used for every source, or to the distributions that the
        values of the sources are drawn from (e.g.,
        `~photutils.simulation.Uniform` or
        `~photutils.simulation.LogUniform`). See `make_sources` for the
        distributions that can be used. A ``'flux'`` key is mapped to
        the parameter named by the ``flux_name`` attribute of ``model``
        if the model has no ``flux`` parameter. Every key must be a
        parameter name of ``model`` other than its x and y position
        parameters, because the source positions are randomly generated,
        and two keys cannot be for the same parameter. The values have
        no units, so the parameters of ``model`` named by the keys also
        must not have units. The values must be within the ``bounds`` of
        the model parameters (e.g., the widths of the `photutils.psf`
        models must be positive). If `None`, only the positions are
        random.

    density : 2D `~numpy.ndarray`, 2D `~astropy.modeling.Model`, \
            callable, or `None`, optional
        The relative density of the sources, which sets where they are
        placed, e.g., a
        `~astropy.modeling.functional_models.Gaussian2D` model for a
        star cluster. It can be a 2D array with the same shape as the
        image, a 2D astropy model, or a function of the x and y pixel
        positions (see `make_sources`). For a dense distribution,
        such as a star cluster, use a small ``min_separation`` to keep
        its shape. If `None`, the sources are uniformly distributed.

    x_name : str or `None`, optional
        The name of the ``model`` parameter for the x position of the
        sources. If `None`, the ``x_name`` attribute of ``model`` is
        used if it has one, and otherwise ``'x_0'`` or ``'x_mean'``.

    y_name : str or `None`, optional
        The name of the ``model`` parameter for the y position of the
        sources. If `None`, the ``y_name`` attribute of ``model`` is
        used if it has one, and otherwise ``'y_0'`` or ``'y_mean'``.

    model_shape : `None`, int, or 2-tuple of int, optional
        The shape around the center (x, y) position of each source that
        is used to evaluate the ``model``. If a single integer is
        provided, a square shape is used. If `None`, the shape of each
        source is determined from the bounding box of the model with
        the parameters of that source, and an error is raised if the
        model does not have a bounding box.

    min_separation : float, optional
        The minimum separation in pixels between the centers of two
        sources. If 0, sources can overlap by chance, as in a real
        image. To keep sources far enough apart to be told apart, use a
        few times their FWHM. With ``density``, a ``min_separation``
        that is large compared with the spacing of the sources in the
        dense parts of the distribution thins them out, so the sources
        are more extended than the distribution they were drawn from
        (see `make_sources`).

    border : `None`, tuple of 2 int, or int, optional
        The (ny, nx) width in pixels of the border along the image edges
        where no source centers are placed (see `make_sources`). If a
        single integer is provided, it is used for both dimensions. If
        `None`, the border is half of ``model_shape``, so that every
        source is fully inside the image. The exception is an even
        ``model_shape`` that equals the image size, for which a source
        can extend one pixel past an edge. If ``model_shape`` is also
        `None`, the border is half of the shape that `make_image` uses
        for the bounding box of the input ``model``. In that case,
        sources with larger bounding boxes than the input ``model``
        (e.g., from a random width) can extend past the image edges.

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

    progress_bar : bool, optional
        Whether to display a progress bar when rendering the sources.
        The progress bar requires that the `tqdm
        <https://tqdm.github.io/>`_ optional dependency be installed.

    Returns
    -------
    data : 2D `~numpy.ndarray` or `~astropy.units.Quantity`
        The simulated image. The image is a `~astropy.units.Quantity` if
        the output of ``model`` has units.

    sources : `~astropy.table.QTable`
        A table of the parameters of the generated sources. It has an
        ``'id'`` column with unique source IDs, ``'x'`` and ``'y'``
        columns with the source positions, and one column for each
        parameter in ``params``, named after the model parameter. This
        table can be input to `make_image` to render the same sources
        again.

    Raises
    ------
    TypeError
        If ``model`` is not an `astropy.modeling.Model` instance, if
        ``n_sources`` is not an integer, if ``shape``, ``model_shape``,
        or ``border`` is not an integer or a pair of integers, if
        ``min_separation`` is not a real number, if ``progress_bar`` is
        not a bool, if ``params`` is not a dictionary or
        other mapping, if a ``params`` value is not a number and has no
        ``sample`` or ``rvs`` method or returns a masked array or a
        `~astropy.units.Quantity`, if ``density`` is not an array, a
        model, or a function, or if its values are masked or are not
        real numbers.

    ValueError
        If ``model`` does not have 2 inputs and 1 output, if
        ``n_sources`` is negative, if ``shape``, ``model_shape``, or
        ``border`` does not have one or two elements, if a ``shape`` or
        ``model_shape`` value is smaller than 1, if a ``border`` value
        is negative, if the border leaves no room for sources within the
        given ``shape``, if ``min_separation`` is negative or not
        finite, if ``x_name`` or ``y_name`` is not a parameter name of
        ``model``, if ``x_name`` and ``y_name`` are the same, if the
        position parameters of ``model`` have units, if a ``params`` key
        is not a parameter name of ``model`` or is the name of its x or
        y position parameter or of a parameter that has units, if two
        ``params`` keys are for the same parameter, if a distribution
        does not return one finite value for each source, if a value is
        not finite or is outside of the bounds of the model parameter,
        if ``density`` is a model that is not two-dimensional, if the
        density values do not have the shape of the image, are negative
        or nonfinite, or are zero everywhere outside of the border, if
        ``model_shape`` is `None` and the model has no bounding box, if
        ``model_shape`` and ``border`` are `None` and the bounding box
        of ``model`` does not have a positive size, or if ``n_sources``
        sources cannot be placed with the given ``min_separation``.

    Warns
    -----
    `~astropy.utils.exceptions.AstropyUserWarning`
        If any sources are skipped because their bounding boxes do not
        have a positive size (e.g., because of a negative width).

    RuntimeWarning
        Issued by `astropy.modeling` for each bounding box with a
        negative size, before the source is skipped. If warnings are
        turned into errors, this warning is raised as an error, and the
        sources are not skipped.

    See Also
    --------
    make_image, make_sources

    Examples
    --------
    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import Uniform, make_random_image
    >>> shape = (150, 200)
    >>> model = CircularGaussianPRF(fwhm=3.5)
    >>> n_sources = 10
    >>> data, sources = make_random_image(
    ...     shape, model, n_sources,
    ...     params={'flux': Uniform(100, 250)},
    ...     min_separation=10, rng=0)
    >>> sources['x'].info.format = '.4f'  # optional format
    >>> sources['y'].info.format = '.4f'
    >>> sources['flux'].info.format = '.4f'
    >>> print(sources)
     id    x        y        flux
    --- -------- -------- --------
      1 124.7010  71.8184 147.9522
      2  57.1408  38.6380 128.1262
      3  15.0391 114.9520 200.8790
      4  10.5411 131.2530 129.2661
      5 157.1417  43.1615 186.6532
      6 175.4470  79.7172 190.3359
      7 141.7274 132.2563 244.3635
      8 107.5270  12.9284 110.8398
      9 179.5533 105.5888 174.9959
     10 157.6171  89.8260 211.6146

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        from photutils.psf import CircularGaussianPRF
        from photutils.simulation import Uniform, make_random_image

        shape = (150, 200)
        model = CircularGaussianPRF(fwhm=3.5)
        n_sources = 10
        data, sources = make_random_image(
            shape, model, n_sources,
            params={'flux': Uniform(100, 250)},
            min_separation=10, rng=0)
        fig, ax = plt.subplots()
        ax.imshow(data, origin='lower')

    Any parameter of the model can be drawn at random. For example,
    these sources are elliptical 2D Gaussians with log-uniform fluxes
    and random widths and orientations:

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        from photutils.psf import GaussianPRF
        from photutils.simulation import LogUniform, Uniform, make_random_image

        model = GaussianPRF()
        params = {'flux': LogUniform(100, 10000),
                  'x_fwhm': Uniform(2, 5),
                  'y_fwhm': Uniform(2, 5),
                  'theta': Uniform(0, 180)}
        data, sources = make_random_image(
            (200, 300), model, 50, params=params,
            model_shape=25, min_separation=10, rng=0)
        fig, ax = plt.subplots()
        ax.imshow(data, origin='lower')
    """
    if not isinstance(model, Model):
        msg = 'model must be a Model instance'
        raise TypeError(msg)
    if model.n_inputs != 2 or model.n_outputs != 1:
        msg = 'model must be a 2D model'
        raise ValueError(msg)

    x_name, y_name = _get_position_names(model, x_name, y_name)
    for name in (x_name, y_name):
        _validate_position_unit(getattr(model, name), name)
    params = _map_params(model, params, x_name, y_name)

    if model_shape is not None:
        model_shape = as_pair('model_shape', model_shape, minimum=1)

    if border is None:
        shape = as_pair('shape', shape, minimum=1)
        if model_shape is not None:
            border_shape = model_shape
        else:
            # The bounding box can depend on the random parameters, so
            # model_shape is left as None to let make_image
            # compute the shape of each source
            border_shape = _default_border_shape(model, x_name, y_name)

        # An even model shape needs the extra half pixel of this border
        # on both sides, which leaves no room for a source if the image
        # has the same size. One pixel less is used in that case.
        border_shape = np.array(border_shape)
        border = np.where(border_shape == shape, (border_shape - 1) // 2,
                          border_shape // 2)
        if np.any(2 * border >= shape):
            msg = (f'The default border of {_int_tuple(border)}, '
                   'which is set from the model shape '
                   f'{_int_tuple(border_shape)}, leaves no room for sources '
                   f'in an image of shape {_int_tuple(shape)}. Input a '
                   'smaller model_shape or a border.')
            raise ValueError(msg)

    sources = make_sources(n_sources, shape=shape, params=params,
                           density=density,
                           min_separation=min_separation,
                           border=border, rng=rng)

    for name in params:
        lower, upper = getattr(model, name).bounds
        if ((lower is not None and np.any(sources[name] < lower))
                or (upper is not None and np.any(sources[name] > upper))):
            msg = (f'The random values of {name!r} must be within the bounds '
                   f'({lower}, {upper}) of the model parameter. Use a '
                   'distribution with limits, e.g., Normal(mean, sigma, '
                   'lower=lower)')
            raise ValueError(msg)

    data = make_image(shape, model, sources, model_shape=model_shape,
                      x_name=x_name, y_name=y_name,
                      progress_bar=progress_bar)

    return data, sources


def make_galaxy_image(shape, psf_model, n_sources, *, rng=None):
    """
    Make a simulated image of galaxies and a table of their parameters.

    The galaxies have Sersic profiles with fluxes, sizes, and shapes
    that are typical of a deep extragalactic field (see
    `make_galaxy_sources` for the details). Their positions are
    uniformly distributed within the image, and galaxies may overlap.
    The galaxies are convolved with the input PSF model.

    The image contains only the galaxies, with no background or noise.
    Add them afterward, e.g., with `make_gaussian_noise`, or with
    `apply_poisson_noise` on the expected counts of the galaxies and
    background, followed by Gaussian read noise.

    This function is a convenience for the combination of
    `make_galaxy_sources` and `make_image`. Use those functions to change
    the galaxies, e.g., their fluxes or positions, before they are
    rendered.

    Parameters
    ----------
    shape : 2-tuple of int or int
        The (ny, nx) shape of the output image. If a single integer is
        provided, it is used for both dimensions.

    psf_model : 2D `astropy.modeling.Model` or `None`
        The PSF model. It must already be integrated over the pixels,
        such as an ePSF or a model whose name ends in ``PRF`` (see
        `make_image`). To add stars to the image, render them with the
        same PSF model. If `None`, the galaxies are not convolved with a
        PSF.

    n_sources : int
        The number of galaxies.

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
    data : 2D `~numpy.ndarray`
        The simulated image of the galaxies, with no background or
        noise.

    sources : `~astropy.table.QTable`
        A table of the galaxies with ``'id'``, ``'x'``, ``'y'``,
        ``'flux'``, ``'r_eff'``, ``'n'``, ``'ellip'``, and ``'theta'``
        columns. The sizes and shapes are those of the galaxies before
        the convolution with the PSF. The table can be input to
        `make_image` with a `SersicSource` model and the same
        ``psf_model`` to render the same image again.

    Raises
    ------
    TypeError
        If ``n_sources`` is not an integer, if ``shape`` is not an
        integer or a pair of integers, or if ``psf_model`` is not a
        model that is integrated over the pixels.

    ValueError
        If ``n_sources`` is negative, if ``shape`` does not have one or
        two elements, if a ``shape`` value is smaller than 1, or if the
        position and flux parameters or the bounding box of
        ``psf_model`` cannot be found.

    See Also
    --------
    make_galaxy_sources, make_image, make_random_image,
    make_gaussian_noise, apply_poisson_noise

    Examples
    --------
    Make an image of 300 galaxies and add Gaussian noise:

    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import make_galaxy_image, make_gaussian_noise
    >>> psf_model = CircularGaussianPRF(fwhm=2.5)
    >>> data, sources = make_galaxy_image((300, 500), psf_model, 300, rng=0)
    >>> data += make_gaussian_noise(data.shape, sigma=2.0, rng=1)
    >>> print(sources.colnames)
    ['id', 'x', 'y', 'flux', 'r_eff', 'n', 'ellip', 'theta']

    .. plot::
        :include-source:

        import matplotlib.pyplot as plt
        from astropy.visualization import simple_norm
        from photutils.psf import CircularGaussianPRF
        from photutils.simulation import make_galaxy_image, make_gaussian_noise

        psf_model = CircularGaussianPRF(fwhm=2.5)
        data, sources = make_galaxy_image((300, 500), psf_model, 300, rng=0)
        data += make_gaussian_noise(data.shape, sigma=2.0, rng=1)
        fig, ax = plt.subplots()
        norm = simple_norm(data, 'sqrt', percent=99.5)
        ax.imshow(data, norm=norm, origin='lower')
    """
    sources = make_galaxy_sources(n_sources, shape=shape, rng=rng)
    data = make_image(shape, SersicSource(), sources, psf_model=psf_model)

    return data, sources


def _make_params_map(model, sources, x_name, y_name, params_map):
    """
    Map the model parameters to the columns of a table of sources.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    sources : `~astropy.table.Table`
        The table of sources.

    x_name, y_name : str
        The names of the model position parameters.

    params_map : dict or `None`
        The input mapping of model parameter names to column names,
        which takes precedence over the matching column names.

    Returns
    -------
    params_map : dict
        A dictionary that maps the names of the model parameters that
        are set by the table to column names.

    Raises
    ------
    TypeError
        If ``params_map`` is not a dictionary or other mapping.

    ValueError
        If a key is not a model parameter name, if a column is not in
        the table, or if a column has invalid units.
    """
    # By default, use the model parameter names as the column names
    # if they are in the table
    column_map = {param: param for param in model.param_names
                  if param in sources.colnames}

    # Map a 'flux' column to the flux parameter of a model that has
    # another name for it
    flux_name = _get_flux_name(model)
    if flux_name is not None and 'flux' in sources.colnames:
        column_map.setdefault(flux_name, 'flux')

    if params_map is None:
        params_map = {}
    elif not isinstance(params_map, Mapping):
        msg = 'params_map must be a dict'
        raise TypeError(msg)
    column_map.update(_map_position_columns(sources.colnames, x_name,
                                            y_name, params_map=params_map))
    # The input params_map takes precedence over the matching column
    # names in sources
    column_map.update(params_map)
    params_map = column_map

    for key, value in params_map.items():
        if key not in model.param_names:
            msg = f'key "{key}" not in model parameter names'
            raise ValueError(msg)
        if value not in sources.colnames:
            msg = f'value "{value}" not in sources column names'
            raise ValueError(msg)

    for name in (x_name, y_name):
        colname = params_map[name]
        _validate_position_unit(sources[colname], colname)
        _validate_position_unit(getattr(model, name), name)

    # The rows of a plain Table do not keep the units of its columns
    colnames = set(params_map.values())
    if 'local_bkg' in sources.colnames:
        colnames.add('local_bkg')
    for colname in colnames:
        column = sources[colname]
        if (getattr(column, 'unit', None) is not None
                and not isinstance(column, u.Quantity)):
            msg = 'sources must be a QTable when its columns have units'
            raise ValueError(msg)

    for key, colname in params_map.items():
        column_unit = getattr(sources[colname], 'unit', None)
        param_unit = getattr(model, key).unit
        if (column_unit is not None and param_unit is not None
                and not column_unit.is_equivalent(param_unit)):
            msg = (f'sources column {colname!r} has units of '
                   f'{column_unit}, which cannot be converted to the '
                   f'units ({param_unit}) of the {key!r} parameter of '
                   'model')
            raise ValueError(msg)

    return params_map


def _make_psf_convolver(model, psf_model, shape, oversample):
    """
    Make the object that renders sources convolved with a PSF model.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    psf_model : `astropy.modeling.Model`
        The PSF model.

    shape : 2-tuple of int
        The shape of the image.

    oversample : int
        The number of samples along each axis of each pixel.

    Returns
    -------
    convolver : `~photutils.simulation._render.PSFConvolver`
        The object that renders the sources.

    Raises
    ------
    TypeError
        If ``psf_model`` is not a model or is not integrated over the
        pixels, or if ``model`` is already integrated over the pixels.

    ValueError
        If the position and flux parameters or the bounding box of
        ``psf_model`` cannot be found.
    """
    # Import here because photutils.psf imports photutils.simulation
    from photutils.psf import GriddedPSFModel, ImagePSF
    from photutils.psf.utils import _get_psf_model_main_params

    if not isinstance(psf_model, Model):
        msg = 'psf_model must be a Model instance'
        raise TypeError(msg)
    image_models = (GriddedPSFModel, ImagePSF)
    name = type(psf_model).__name__
    if name.endswith('PSF') and not isinstance(psf_model, image_models):
        msg = (f'psf_model {name} is not integrated over the pixels. Use an '
               'ImagePSF, a GriddedPSFModel, or a model whose name ends in '
               'PRF.')
        raise TypeError(msg)
    if type(model).__name__.endswith('PRF') or isinstance(model,
                                                          image_models):
        msg = ('model is already integrated over the pixels, so it cannot be '
               'convolved with psf_model. To render stars, input the PSF '
               'model as model without psf_model.')
        raise TypeError(msg)

    x_name, y_name, flux_name = _get_psf_model_main_params(psf_model)
    psf_model = psf_model.copy()
    flux_unit = getattr(psf_model, flux_name).unit
    for param, value in ((x_name, 0), (y_name, 0),
                         (flux_name, 1 if flux_unit is None
                          else 1 * flux_unit)):
        setattr(psf_model, param, value)
    try:
        psf_shape = _model_shape_from_bbox(psf_model)
    except ValueError as exc:
        msg = 'psf_model must have a bounding box'
        raise ValueError(msg) from exc
    if _bbox_moves_with_source(psf_model, x_name, y_name):
        psf_shape = _model_shape_from_bbox(psf_model, position=(0, 0))

    return PSFConvolver(psf_model, (x_name, y_name), psf_shape, shape,
                        oversample)


def _render_source(model, xypos, model_shape, shape, *, oversample=None,
                   convolver=None):
    """
    Render one source.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model, with the parameters of the source.

    xypos : 2-tuple of float
        The (x, y) position of the source.

    model_shape : 2-tuple of int
        The shape of the region around the source where the model is
        evaluated.

    shape : 2-tuple of int
        The shape of the image.

    oversample : int or `None`, optional
        The number of samples along each axis of each pixel. If `None`,
        the model is evaluated at the center of each pixel.

    convolver : `~photutils.simulation._render.PSFConvolver` or `None`, \
            optional
        The object that renders sources convolved with a PSF model.

    Returns
    -------
    slices : tuple of 2 slice or `None`
        The (y, x) slices of the image that the source covers, or `None`
        if it does not reach the image.

    cutout : 2D `~numpy.ndarray`, `~astropy.units.Quantity`, or `None`
        The flux of the source in each pixel of ``slices``. It has units
        only if ``oversample`` is `None` and the model has units.
    """
    if convolver is not None:
        return convolver.render(model, xypos, model_shape)

    try:
        slices, _ = overlap_slices(shape, model_shape, xypos[::-1],
                                   mode='trim')
    except NoOverlapError:
        return None, None
    if oversample is not None:
        return slices, integrate_pixels(model, slices, xypos, oversample)
    yy, xx = np.mgrid[slices]
    return slices, model(xx, yy)


def _default_border_shape(model, x_name, y_name):
    """
    Get the model shape that sets the default border of
    `make_random_image` from the bounding box of the input model.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    x_name, y_name : str
        The names of the model position parameters.

    Returns
    -------
    border_shape : 2-tuple of int
        The model shape.

    Raises
    ------
    ValueError
        If the model does not have a bounding box or if its bounding box
        does not have a positive size.
    """
    try:
        border_shape = _model_shape_from_bbox(model)
    except ValueError as exc:
        msg = ('model_shape must be specified if the model does not have a '
               'bounding_box attribute')
        raise ValueError(msg) from exc

    if min(border_shape) < 1:
        msg = ('The bounding box of the input model does not have a positive '
               f'size (its shape is {border_shape}), so it cannot set the '
               'default border. Give the input model a positive width, '
               'or input model_shape or border.')
        raise ValueError(msg)

    if _bbox_moves_with_source(model, x_name, y_name):
        position = (getattr(model, y_name).value,
                    getattr(model, x_name).value)
        border_shape = _model_shape_from_bbox(model, position=position)

    return border_shape


def _int_tuple(values):
    """
    Convert values to a tuple of Python integers for an error message.

    Parameters
    ----------
    values : array_like
        The integer values.

    Returns
    -------
    result : tuple of int
        The values as Python integers.
    """
    return tuple(int(value) for value in values)


def _validate_position_unit(value, name):
    """
    Validate that a source position does not have units.

    Parameters
    ----------
    value : column, `~astropy.units.Quantity`, or parameter
        The table column (a `~astropy.table.Column`, or a
        `~astropy.units.Quantity` for a `~astropy.table.QTable` column
        with units) or the `~astropy.modeling.Parameter` of a position.

    name : str
        The name of the column or parameter used in the error message.

    Raises
    ------
    ValueError
        If ``value`` has a unit, including a dimensionless one.
    """
    unit = getattr(value, 'unit', None)
    if unit is not None:
        unit = str(unit) or 'dimensionless'
        msg = ('The source positions must not have units, but '
               f'{name!r} has a unit of {unit!r}')
        raise ValueError(msg)


def _map_params(model, params, x_name, y_name):
    """
    Map and validate the ``params`` keys of
    `make_random_image` against the model parameter names.

    Parameters
    ----------
    model : `astropy.modeling.Model`
        The source model.

    params : dict or `None`
        A dictionary that maps parameter names to numbers or
        distributions.

    x_name, y_name : str
        The names of the model position parameters.

    Returns
    -------
    params : dict
        A dictionary keyed by model parameter names.

    Raises
    ------
    TypeError
        If ``params`` is not a dictionary or other mapping.

    ValueError
        If a key is not a model parameter name, is a position parameter
        name, or is the name of a model parameter that has units, or if
        two keys are for the same model parameter.
    """
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        msg = 'params must be a dict'
        raise TypeError(msg)

    flux_name = _get_flux_name(model)
    result = {}
    for key, value in params.items():
        param = key
        if key == 'flux' and flux_name is not None:
            # Map the flux key to the model's flux parameter name
            param = flux_name
        if param in (x_name, y_name):
            msg = (f'params cannot contain {key!r} because '
                   'the source positions are randomly generated')
            raise ValueError(msg)
        if param not in model.param_names:
            msg = (f'{key!r} is not a parameter of model, whose '
                   f'parameters are {model.param_names}')
            raise ValueError(msg)
        if getattr(model, param).unit is not None:
            msg = (f'Parameter {param!r} of model has units, but random '
                   'values do not. Use a model without units, or add the '
                   'units to the table from make_sources and input it '
                   'to make_image.')
            raise ValueError(msg)
        if param in result:
            msg = ('params has more than one key for the '
                   f'{param!r} parameter of model')
            raise ValueError(msg)
        result[param] = value
    return result


def _bbox_moves_with_source(model, x_name, y_name):
    """
    Determine if the model bounding box moves with the source position.

    The bounding box does not move if it was set by the user to fixed
    limits. In that case, its offset from the source position has no
    meaning.

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The source model, which must have a bounding box.

    x_name, y_name : str
        The names of the model position parameters.

    Returns
    -------
    result : bool
        Whether the bounding box moves with the source position.
    """
    model = model.copy()
    centers = []
    for position in (0.0, 10.0):
        setattr(model, x_name, position)
        setattr(model, y_name, position)
        centers.append(np.mean(model.bounding_box.bounding_box(), axis=1))
    return np.allclose(centers[1] - centers[0], 10.0)


def _model_shape_from_bbox(model, *, position=None):
    """
    Calculate the model shape from the model bounding box.

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The 2D model to be used to render the sources.

    position : `None` or 2-tuple of float, optional
        The (y, x) position of the source. If given, the shape is made
        large enough for a region centered at this position to include
        all of the bounding box. If `None`, the shape is the size of the
        bounding box.

    Returns
    -------
    model_shape : 2-tuple of int
        The shape around the (x, y) center of the model that will be
        used to evaluate the model.

    Raises
    ------
    ValueError
        If the model does not have a bounding_box attribute.
    """
    # The property makes a new bounding box object on every access, which
    # is slow, so it is accessed only once
    try:
        model_bbox = model.bounding_box
    except NotImplementedError as exc:
        msg = 'model does not have a bounding_box attribute'
        raise ValueError(msg) from exc

    bbox = model_bbox.bounding_box()
    sizes = [upper - lower for lower, upper in bbox]
    if position is not None and min(sizes) > 0:
        for i, (lower, upper) in enumerate(bbox):
            offset = abs(0.5 * (lower + upper) - position[i])
            # Ignore rounding errors, which could add a pixel
            if offset > 1e-6:
                sizes[i] += 2 * offset

    return tuple(int(np.ceil(size)) for size in sizes)
