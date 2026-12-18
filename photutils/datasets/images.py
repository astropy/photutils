# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for making simulated images from astropy models.
"""

import astropy.units as u
import numpy as np
from astropy.convolution import discretize_model
from astropy.modeling import Model
from astropy.nddata import NoOverlapError
from astropy.table import Table

from photutils.utils._deprecation import deprecated
from photutils.utils._overlap import overlap_slices
from photutils.utils._progress_bars import add_progress_bar
from photutils.utils._validation import as_pair, validate_choice

__all__ = ['make_model_image']

__doctest_skip__ = ['*']


@deprecated('3.2', alternative='photutils.simulation.make_image',
            until='4.0')
def make_model_image(shape, model, params_table, *, model_shape=None,
                     bbox_factor=None, x_name='x_0', y_name='y_0',
                     params_map=None, discretize_method='center',
                     discretize_oversample=10, progress_bar=False):
    """
    Make a 2D image containing sources generated from a user-specified
    astropy 2D model.

    The model parameters for each source are taken from the input
    ``params_table`` table. By default, the table is searched for column
    names that match model parameter names and the values specified by
    ``x_name`` and ``y_name``. However, the user can specify a different
    mapping between model parameter names and column names using the
    ``params_map`` keyword.

    Parameters
    ----------
    shape : 2-tuple of int or int
        The shape of the output image. If a single integer is provided,
        it will be used for both dimensions.

    model : 2D `astropy.modeling.Model`
        The 2D model to be used to render the sources. The model must
        be two-dimensional, meaning that it accepts 2 inputs (i.e.,
        (x, y)) and has 1 output. The model must have parameters for
        the x and y positions of the sources. Typically, these
        parameters are named 'x_0' and 'y_0', but the parameter names
        can be specified using the ``x_name`` and ``y_name`` keywords.

    params_table : `~astropy.table.Table`
        A table containing the model parameters for each source. Each
        row of the table corresponds to a source whose model parameters
        are defined by the column names, which must match the model
        parameter names. The table must contain columns for the x
        and y positions of the sources. The column names for the x
        and y positions can be specified using the ``x_name`` and
        ``y_name`` keywords. Model parameters not defined in the table
        or ``params_map`` keep the values of the input ``model``. To
        attach units to model parameters, ``params_table`` must be input
        as a `~astropy.table.QTable`. Rows that contain any nonfinite
        model parameters will be skipped.

        If the table contains a column named ``'model_shape'``, then
        the values in that column will be used to override the
        ``model_shape`` keyword and model ``bounding_box`` for each
        source. This can be used to render each source with a different
        shape.

        If the table contains a column named ``'local_bkg'``, then the
        per-pixel local background values in that column will be
        added to each model source over the region defined by its
        ``model_shape``. Where the ``model_shape`` regions of sources
        overlap, the mean of their local backgrounds is added (see
        Notes below). A source with a nonfinite ``'local_bkg'`` value
        is rendered without a local background, and that value is left
        out of the mean. The ``'local_bkg'`` column must have the same
        flux units as the output image (e.g., if the input ``model``
        has 'amplitude' or 'flux' parameters with units). Including
        ``'local_bkg'`` should be used with care, especially in crowded
        fields where the ``model_shape`` of sources overlap (see Notes
        below).

        Except for the ``'model_shape'`` and ``'local_bkg'`` columns,
        columns whose names do not match a model parameter name are
        ignored unless they are mapped to a model parameter by
        ``params_map``.

    model_shape : 2-tuple of int, int, or `None`, optional
        The shape around the (x, y) center of each source that will be
        used to evaluate the ``model``. If ``model_shape`` is a scalar
        integer, then a square shape of size ``model_shape`` will be
        used. If `None`, then the bounding box of the model will be
        used (which can optionally be scaled using the ``bbox_factor``
        keyword if the model supports it). If the model does not have
        a ``bounding_box`` attribute, then either this keyword or a
        ``'model_shape'`` column in ``params_table`` must be
        specified. If specified, this keyword overrides the model
        ``bounding_box`` attribute. To use a different shape for
        each source, include a column named ``'model_shape'`` in the
        ``params_table``. For that case, this keyword is ignored.

    bbox_factor : `None` or float, optional
        The multiplicative factor to pass to the model ``bounding_box``
        method to determine the model shape. If the model
        ``bounding_box`` method does not accept a ``factor`` keyword,
        then this keyword is ignored. If `None`, the default model
        bounding box will be used. This keyword is ignored if
        ``model_shape`` is specified or if the ``params_table`` contains
        a ``'model_shape'`` column. Note that some Photutils PSF models
        have a ``bbox_factor`` keyword that is used to define the model
        bounding box. In that case, this keyword is ignored.

    x_name : str, optional
        The name of the ``model`` parameter that corresponds to the x
        position of the sources. This value must also be a column name
        in ``params_table`` unless ``params_map`` maps this parameter
        to a different column.

    y_name : str, optional
        The name of the ``model`` parameter that corresponds to the y
        position of the sources. This value must also be a column name
        in ``params_table`` unless ``params_map`` maps this parameter
        to a different column.

    params_map : dict or None, optional
        A dictionary mapping the model parameter names to the column
        names in the input ``params_table``. The dictionary keys are
        the model parameter names and the values are the column names
        in the input ``params_table``. This can be used to map column
        names to model parameter names that are different. For example,
        if the input column name is 'flux_f200w' and the model parameter
        name is 'flux', then use ``params_map={'flux': 'flux_f200w'}``.
        This dictionary may also be used to map the model x and y
        parameters to columns with names other than ``x_name`` and
        ``y_name``. In that case, the dictionary keys for the positions
        must be the ``x_name`` and ``y_name`` parameter names. If
        those keys are not in the dictionary, the ``x_name`` and
        ``y_name`` columns are used.

    discretize_method : {'center', 'interp', 'oversample', 'integrate'}, \
            optional
        One of the following methods for discretizing the model on the
        pixel grid:

        * ``'center'`` (default)
          Discretize model by taking the value at the center of the
          pixel bins. This method should be used for ePSF/PRF single or
          gridded models, which are already integrated over the pixels.

        * ``'interp'``
          Discretize model by bilinearly interpolating between the
          values at the corners of the pixel bins.

        * ``'oversample'``
          Discretize model by taking the average of model values
          in the pixel bins on an oversampled grid. Use the
          ``discretize_oversample`` keyword to set the integer
          oversampling factor.

        * ``'integrate'``
          Discretize model by integrating the model over the pixel bins
          using `scipy.integrate.dblquad`. This mode conserves the model
          integral on a subpixel scale, but it is *extremely* slow.

        The ``'oversample'`` or ``'integrate'`` method should be used
        for a model that is not integrated over the pixels, such as the
        `photutils.psf` analytic models whose names end in ``PSF``.
        Neither should be used for an ePSF/PRF model, which would then
        be integrated over the pixels twice.

    discretize_oversample : int, optional
        The integer oversampling factor used when
        ``discretize_method='oversample'``. This keyword is ignored
        otherwise.

    progress_bar : bool, optional
        Whether to display a progress bar while adding the sources
        to the image. The progress bar requires that the `tqdm
        <https://tqdm.github.io/>`_ optional dependency be installed.

    Returns
    -------
    array : 2D `~numpy.ndarray` or `~astropy.units.Quantity`
        The rendered image containing the model sources. The image is
        a `~astropy.units.Quantity` if the model output has units
        (e.g., if ``params_table`` is a `~astropy.table.QTable` with a
        flux column that has units).

    Raises
    ------
    TypeError
        If ``model`` is not an `astropy.modeling.Model` instance or if
        ``params_table`` is not an `~astropy.table.Table`.

    ValueError
        If ``shape`` or ``model_shape`` does not have one or two
        elements, if ``model`` does not have 2 inputs and 1 output, if
        ``discretize_method`` is invalid, if a ``params_map`` key is
        not a model parameter name, if a required column is not in
        ``params_table``, if the model has no ``bounding_box``
        attribute and no model shape is specified, if the
        ``'local_bkg'`` column does not have the same flux units as
        the output image, or if a ``params_table`` column has units
        and ``params_table`` is not a `~astropy.table.QTable`.

    Notes
    -----
    The local background value around each source is optionally included
    using the ``'local_bkg'`` column in the input ``params_table``. This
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
    .. code-block:: python

        import matplotlib.pyplot as plt
        from astropy.modeling.models import Moffat2D
        from photutils.datasets import (make_model_image,
                                        make_random_models_table)

        model = Moffat2D()
        n_sources = 25
        shape = (100, 100)
        param_ranges = {'amplitude': [100, 200],
                        'x_0': [0, shape[1]],
                        'y_0': [0, shape[0]],
                        'gamma': [1, 2],
                        'alpha': [1, 2]}
        params = make_random_models_table(n_sources, param_ranges, seed=0)

        model_shape = (15, 15)
        data = make_model_image(shape, model, params, model_shape=model_shape)

        fig, ax = plt.subplots()
        ax.imshow(data, origin='lower')
        fig.tight_layout()

    .. code-block:: python

        import matplotlib.pyplot as plt
        import numpy as np
        from astropy.modeling.models import Gaussian2D
        from photutils.datasets import make_model_image, make_model_params

        model = Gaussian2D()
        shape = (500, 500)
        n_sources = 100
        params = make_model_params(shape, n_sources, x_name='x_mean',
                                   y_name='y_mean', min_separation=25,
                                   amplitude=(100, 500), x_stddev=(1, 3),
                                   y_stddev=(1, 3), theta=(0, np.pi))
        model_shape = (25, 25)
        data = make_model_image(shape, model, params, model_shape=model_shape,
                                x_name='x_mean', y_name='y_mean')

        fig, ax = plt.subplots()
        ax.imshow(data, origin='lower')
        fig.tight_layout()
    """
    shape = as_pair('shape', shape, minimum=1)

    if not isinstance(model, Model):
        msg = 'model must be a Model instance'
        raise TypeError(msg)
    if model.n_inputs != 2 or model.n_outputs != 1:
        msg = 'model must be a 2D model'
        raise ValueError(msg)
    if not isinstance(params_table, Table):
        msg = 'params_table must be an astropy Table'
        raise TypeError(msg)

    validate_choice(discretize_method, 'discretize_method',
                    ('center', 'interp', 'oversample', 'integrate'))
    if discretize_method == 'interp':
        discretize_method = 'linear_interp'

    xypos_map = {x_name: x_name, y_name: y_name}

    # By default, use the model parameter names as the column names
    # if they are in the table
    params_to_set = set(params_table.colnames) & set(model.param_names)
    xypos_map.update({param: param for param in params_to_set})

    if params_map is not None:
        # params_map takes precedence over x_name and y_name and
        # any matching column names in params_table
        xypos_map.update(params_map)
    params_map = xypos_map

    for key, value in params_map.items():
        if key not in model.param_names:
            msg = f'key "{key}" not in model parameter names'
            raise ValueError(msg)
        if value not in params_table.colnames:
            msg = f'value "{value}" not in params_table column names'
            raise ValueError(msg)

    if model_shape is not None:
        model_shape = as_pair('model_shape', model_shape, minimum=1)

    variable_shape = False
    if 'model_shape' in params_table.colnames:
        model_shape = np.array([as_pair('model_shape', mshape,
                                        minimum=1)
                                for mshape in params_table['model_shape']])
        variable_shape = True

    if model_shape is None:
        try:
            _ = model.bounding_box
        except NotImplementedError as exc:
            msg = ('model_shape must be specified if the model does not '
                   'have a bounding_box attribute')
            raise ValueError(msg) from exc

    has_local_bkg = 'local_bkg' in params_table.colnames
    if has_local_bkg:
        local_bkg = params_table['local_bkg']
        bkg_finite = np.isfinite(local_bkg)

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
        unit = getattr(params_table[param], 'unit', None)
        setattr(model, key, 1 if unit is None else 1 * unit)
    result = model(0, 0)
    if isinstance(result, u.Quantity):
        image <<= result.unit

    if has_local_bkg:
        # The sum of the local backgrounds of the sources whose
        # model_shape regions contain each pixel, and the number of
        # those sources
        bkg_sum = np.zeros_like(image)
        n_bkg_sources = np.zeros(shape, dtype=np.int32)

    if progress_bar:
        desc = 'Add model sources'
        params_table = add_progress_bar(params_table, desc=desc)

    for i, source in enumerate(params_table):
        params = {key: source[param] for key, param in params_map.items()}

        # Skip sources that have any nonfinite parameter
        if not all(np.isfinite(value) for value in params.values()):
            continue

        try:
            for key, value in params.items():
                setattr(model, key, value)
        except u.UnitsError as exc:
            msg = ('params_table must be a QTable when its columns have '
                   'units')
            raise ValueError(msg) from exc

        # This assumes that if the user also uses params_table to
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
            mod_shape = _model_shape_from_bbox(model, bbox_factor=bbox_factor)
        else:
            mod_shape = model_shape

        try:
            slc_lg, _ = overlap_slices(shape, mod_shape, (y0, x0), mode='trim')
        except NoOverlapError:
            continue

        if discretize_method == 'center':
            yy, xx = np.mgrid[slc_lg]
            subimg = model(xx, yy)
        else:
            x_range = (slc_lg[1].start, slc_lg[1].stop)
            y_range = (slc_lg[0].start, slc_lg[0].stop)
            subimg = discretize_model(model, x_range=x_range,
                                      y_range=y_range,
                                      mode=discretize_method,
                                      factor=discretize_oversample)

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

    if has_local_bkg:
        # Add the mean local background of the sources at each pixel.
        # The operations are in place to avoid image-sized temporary
        # arrays.
        np.maximum(n_bkg_sources, 1, out=n_bkg_sources)
        bkg_sum /= n_bkg_sources
        image += bkg_sum

    return image


def _model_shape_from_bbox(model, *, bbox_factor=None):
    """
    Calculate the model shape from the model bounding box.

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The 2D model to be used to render the sources.

    bbox_factor : `None` or float, optional
        The multiplicative factor to pass to the model ``bounding_box``
        method to determine the model shape. If the model
        ``bounding_box`` method does not accept a ``factor`` keyword,
        then this keyword is ignored. If `None`, the default model
        bounding box will be used.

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
    try:
        _ = model.bounding_box
    except NotImplementedError as exc:
        msg = 'model does not have a bounding_box attribute'
        raise ValueError(msg) from exc

    if bbox_factor is not None:
        try:
            bbox = model.bounding_box(factor=bbox_factor)
        except NotImplementedError:
            bbox = model.bounding_box.bounding_box()
    else:
        bbox = model.bounding_box.bounding_box()

    return (int(np.ceil(bbox[0][1] - bbox[0][0])),
            int(np.ceil(bbox[1][1] - bbox[1][0])))
