# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Base aperture classes.
"""

import abc
import re
import textwrap
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from photutils.aperture._batch_photometry import (FLAG_COL_BBOX_CLIPPED,
                                                  FLAG_COL_MASKED,
                                                  FLAG_COL_N_PIXELS,
                                                  FLAG_COL_NONFINITE_DATA,
                                                  FLAG_COL_NONFINITE_ERROR,
                                                  FLAG_COL_SEG,
                                                  FLAG_COL_UNCORRECTED,
                                                  FLAG_COL_VALID, N_FLAG_COLS,
                                                  batch_aperture_sums)
from photutils.aperture._common import (batch_driver_inputs,
                                        validate_mask_method)
from photutils.aperture._segmentation import (make_segmentation_exclusion,
                                              process_segmentation_inputs)
from photutils.aperture.bounding_box import BoundingBox
from photutils.aperture.flags import APERTURE_FLAGS, _counts_to_flag_bits
from photutils.aperture.mask import ApertureMask
from photutils.utils._deprecation import (deprecated,
                                          deprecated_positional_kwargs)
from photutils.utils._flags import define_flag_docstring
from photutils.utils._misc import (deepcopy_instance,
                                   get_cached_property_names,
                                   split_masked_array)
from photutils.utils._repr import (Placeholder, format_value, get_param_value,
                                   make_str)
from photutils.utils._validation import validate_array, validate_origin

__all__ = ['Aperture', 'PixelAperture', 'SkyAperture']


# Canonical descriptions of the ``method`` and ``subpixels`` parameters
# shared by many aperture and profile docstrings. The text is stored
# without leading indentation and is reindented to match the
# placeholder by ``_update_method_subpixels_docstring``.
_METHOD_INTRO = """\
method : {'exact', 'center', 'subpixel'}, optional
    The method used to determine the pixel weights (the fraction
    of the pixel area covered by the aperture):"""

_METHOD_BULLETS = """\
* ``'exact'`` (default):
  Calculates the exact geometric overlap area. Weights are
  continuous in the range [0, 1].

* ``'center'``:
  Binary weighting based on the pixel center. Weights are
  either 0 or 1. A pixel is included only if its center lies
  strictly inside the aperture. Pixel centers lying exactly
  on the outer aperture boundary are excluded (weight 0). For
  an annulus, pixel centers lying exactly on the inner boundary
  are included (weight 1).

* ``'subpixel'``:
  Approximates the overlap by averaging binary samples on a
  subgrid. The number of samples is set by the ``subpixels``
  parameter. Weights are discrete in the range [0, 1]. A
  subpixel is included only if its center lies strictly
  inside the aperture. Subpixel centers lying exactly on the
  outer aperture boundary are excluded (weight 0). For an
  annulus, subpixel centers lying exactly on the inner boundary
  are included."""

_SUBPIXELS_DOC = """\
subpixels : int, optional
    The subsampling factor per axis used with the ``'subpixel'``
    method. Each pixel is divided into a grid of ``subpixels**2``
    subpixels to approximate the overlap. This parameter is
    ignored for other methods."""

_METHOD_SUBPIXELS_DOC = (
    _METHOD_INTRO + '\n\n'
    + textwrap.indent(_METHOD_BULLETS, '    ') + '\n\n'
    + _SUBPIXELS_DOC)

_SEGMENTATION_DOC = """\
segmentation_image : `~photutils.segmentation.SegmentationImage` or \
`None`, optional
    A segmentation image with the same shape as ``data``, where
    background pixels have a value of 0 and sources are labeled with
    positive integers. It is used to mask or correct neighboring
    sources within each aperture according to the ``mask_method``
    keyword. This keyword is required if ``mask_method`` is not
    ``'none'`` and is ignored if ``mask_method`` is ``'none'`` (the
    default). The ``labels`` keyword must also be input for the
    ``'mask'``, ``'source_only'``, and ``'correct'`` methods so that the
    correct target source is used for each aperture.

labels : int, 1D array_like, or `None`, optional
    The source label(s) in ``segmentation_image`` associated
    with the aperture position(s). ``labels`` is required if
    ``segmentation_image`` is input and ``mask_method`` is
    ``'mask'``, ``'source_only'``, or ``'correct'``. It is not used
    if ``mask_method`` is ``'none'`` or ``'background_only'``.
    ``labels`` must have the same length as the number of aperture
    positions, and each nonzero label must be present in the
    ``segmentation_image`` (unless ``mask_method`` is ``'none'`` or
    ``'background_only'``). A label of 0 disables the segmentation
    masking for that aperture.

mask_method : {'none', 'mask', 'source_only', 'background_only', \
        'correct'}, optional
    The method used to handle neighboring sources within each aperture
    using the ``segmentation_image``:

    * ``'none'`` (default):
      The ``segmentation_image`` is ignored and all pixels within the
      aperture are included.

    * ``'mask'``:
      Pixels belonging to neighboring sources (i.e., labeled but not
      the target source) are excluded.

    * ``'source_only'``:
      Only pixels belonging to the target source are included. Both
      neighboring sources and background pixels are excluded.

    * ``'background_only'``:
      Only background pixels are included. Pixels belonging to any
      source are excluded, including the source at the aperture
      position (if any). This method is intended for estimating the
      local background, e.g., within an annulus aperture. The
      ``labels`` keyword is not used.

    * ``'correct'``:
      Pixels belonging to neighboring sources are replaced by the
      values of the pixels mirrored across the aperture center. If a
      mirror pixel is unavailable, the pixel is excluded."""

_COMPUTE_OVERLAP_DOC = """\
Parameters
----------
edges : tuple of float
    The ``(xmin, xmax, ymin, ymax)`` pixel edges of the aperture
    bounding box, after recentering the aperture at the origin.

nx, ny : int
    The number of pixels in the x and y directions.

use_exact : int
    Whether to compute the exact overlap area (1) or to use
    subpixel sampling (0).

subpixels : int
    The number of subpixels in each dimension used when
    ``use_exact`` is 0.

Returns
-------
overlap : 2D `~numpy.ndarray`
    The fraction of each pixel that overlaps the aperture. The
    values are between 0 (no overlap) and 1 (full overlap)."""

# Bullet list of the aperture quality flags, generated from the central
# flag registry, used in docstrings via the ``flag_descriptions``
# placeholder.
_FLAG_DESCRIPTIONS_DOC = '\n'.join(define_flag_docstring(APERTURE_FLAGS))

# Mapping of placeholder tags to their replacement text. Each tag must
# appear alone on its own line in a docstring. The leading indentation
# of the placeholder is applied to the inserted text.
_DOC_PLACEHOLDERS = {
    'method_subpixels_descriptions': _METHOD_SUBPIXELS_DOC,
    'method_bullets': _METHOD_BULLETS,
    'subpixels_description': _SUBPIXELS_DOC,
    'segmentation_descriptions': _SEGMENTATION_DOC,
    'flag_descriptions': _FLAG_DESCRIPTIONS_DOC,
    'compute_overlap_docs': _COMPUTE_OVERLAP_DOC,
}

_DOC_PLACEHOLDER_RE = re.compile(
    r'^([ \t]*)<(' + '|'.join(_DOC_PLACEHOLDERS) + r')>[ \t]*$',
    re.MULTILINE)


def _update_method_subpixels_docstring(obj):
    """
    Decorator to insert standard ``method``, ``subpixels``, and related
    parameter descriptions into a docstring.

    The following placeholders are supported, each of which must appear
    alone on its own line. The leading indentation of the placeholder is
    applied to the inserted text, so the same source descriptions can be
    used at any docstring indentation level.

    * ``<method_subpixels_descriptions>`` : the full ``method`` and
      ``subpixels`` parameter descriptions.

    * ``<method_bullets>`` : only the ``'exact'``, ``'center'``, and
      ``'subpixel'`` bullet list, e.g., for a parameter that uses a
      custom name and introduction.

    * ``<subpixels_description>`` : only the ``subpixels`` parameter
      description.

    * ``<segmentation_descriptions>`` : the ``segmentation_image``,
      ``labels``, and ``mask_method`` parameter descriptions.

    * ``<flag_descriptions>`` : the bullet list of aperture quality
      flags.

    * ``<compute_overlap_docs>`` : the Parameters and Returns sections
      of the ``_compute_overlap`` method.

    Parameters
    ----------
    obj : function or type
        The function or class whose docstring will be updated.

    Returns
    -------
    obj : function or type
        The input ``obj`` with its ``__doc__`` updated in place.
    """
    docstring = obj.__doc__
    if docstring is None:
        return obj

    def replace(match):
        indent = match.group(1)
        return textwrap.indent(_DOC_PLACEHOLDERS[match.group(2)], indent)

    obj.__doc__ = _DOC_PLACEHOLDER_RE.sub(replace, docstring)
    return obj


def _enable_batch_photometry(cls):
    """
    Class decorator that opts a `PixelAperture` subclass in to the
    batch Cython photometry driver.

    The decorator records the decorated class itself, and the batch
    driver is used only when an instance's own class was decorated
    (see ``PixelAperture._batch_photometry``). The opt-in therefore
    does not propagate to subclasses. An undecorated subclass may
    override behavior (e.g., ``to_mask``) that the batch driver would
    not honor, so it uses the mask-based code path unless it is
    explicitly decorated as well. A decorated class must provide the
    ``_batch_shape_params`` hook (which may be inherited).

    Parameters
    ----------
    cls : type
        The aperture class to opt in.

    Returns
    -------
    cls : type
        The input class, with the opt-in recorded.
    """
    cls._batch_photometry_class = cls
    return cls


@dataclass(frozen=True)
class _ApertureResults:
    """
    The results of `PixelAperture._photometry`.

    Attributes
    ----------
    flux : `~numpy.ndarray` or `~astropy.units.Quantity`
        The sum of the data within each aperture.

    flux_err : `~numpy.ndarray` or `~astropy.units.Quantity`
        The uncertainty in the sum of the data within each aperture.

    area : `~astropy.units.Quantity`
        The total unmasked overlap area of each aperture (in pix**2).

    flags : `~numpy.ndarray`
        The bitwise quality flags for each aperture. See
        `~photutils.aperture.decode_aperture_flags` for decoding flag
        values.
    """

    flux: np.ndarray
    flux_err: np.ndarray
    area: np.ndarray
    flags: np.ndarray


class Aperture(metaclass=abc.ABCMeta):
    """
    Abstract base class for all apertures.
    """

    _params = ()

    def __len__(self):
        if self.isscalar:
            msg = f'A scalar {self.__class__.__name__!r} object has no len()'
            raise TypeError(msg)
        return self.shape[0]

    def __getitem__(self, index):
        if self.isscalar:
            msg = (f'A scalar {self.__class__.__name__!r} object cannot be '
                   'indexed')
            raise TypeError(msg)

        # Transplant the already-validated shape parameters directly
        # into the new instance instead of revalidating them through
        # __init__ (e.g., the polygon simple-polygon check is O(n^2) in
        # the number of vertices). Only the sliced positions are set
        # through their descriptor.
        newobj = self.__class__.__new__(self.__class__)
        newobj.positions = self.positions[index]
        for param in self._params:
            if param != 'positions':
                newobj.__dict__[param] = getattr(self, param)
        return newobj

    def __iter__(self):
        for i in range(len(self)):
            yield self.__getitem__(i)

    def _format_param(self, param, *, prefix):
        """
        Format a parameter value for the repr or str.

        A NumPy array (e.g., the pixel positions or the polygon vertex
        offsets) is shown in full, with its rows aligned after
        ``prefix``, the text that precedes it on its line. Other values
        are formatted with `format_value`.
        """
        value = get_param_value(self, param)
        if not isinstance(value, np.ndarray) or value.ndim == 0:
            return format_value(value)

        unit = ''
        if isinstance(value, u.Quantity):
            unit = f' {value.unit}'
            value = value.value
        return np.array2string(value, separator=', ', prefix=prefix) + unit

    def __repr__(self):
        # The positions are the first positional argument of every
        # aperture class.
        text = f'{self.__class__.__name__}('
        for i, param in enumerate(self._params):
            if i > 0:
                text += ', '
            if param != 'positions':
                text += f'{param}='
            prefix = text.rsplit('\n', maxsplit=1)[-1]
            text += self._format_param(param, prefix=prefix)
        return f'{text})'

    def __str__(self):
        overrides = {param: Placeholder(self._format_param(
            param, prefix=f'{param}: ')) for param in self._params}
        return make_str(self, self._params, overrides=overrides)

    def __eq__(self, other):
        """
        Equality operator for `Aperture`.

        All Aperture properties are compared for strict equality except
        for Quantity parameters, which allow for different units if they
        are directly convertible.
        """
        if not isinstance(other, self.__class__):
            return False

        self_params = list(self._params)
        other_params = list(other._params)

        # Check that both have identical parameters
        if self_params != other_params:
            return False

        # Now check the parameter values.
        # Note that Quantity comparisons allow for different units if they
        # are directly convertible (e.g., 1.0 * u.deg == 60.0 * u.arcmin)
        try:
            for param in self_params:
                # np.any is used for SkyCoord array comparisons
                if np.any(getattr(self, param) != getattr(other, param)):
                    return False
        except (TypeError, ValueError):
            # A TypeError is raised by a SkyCoord comparison when
            # the two coordinates do not have equivalent frames. A
            # ValueError is raised by an array comparison when the two
            # parameters do not broadcast together (e.g., polygons with
            # different numbers of vertices). Both mean the apertures
            # are not equal, so return False instead of propagating the
            # exception.
            return False

        return True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # The cached-property names are found once, when the class is
        # created, so the class is never modified while other threads
        # may read it
        cls._cached_properties = get_cached_property_names(cls)

    def copy(self):
        """
        Make a deep copy of this object.

        Returns
        -------
        result : `Aperture`
            A deep copy of the Aperture object.
        """
        params_copy = {}
        for param in list(self._params):
            params_copy[param] = deepcopy(getattr(self, param))
        return self.__class__(**params_copy)

    def __deepcopy__(self, memo):
        # Other threads may add cached properties while the copy runs
        return deepcopy_instance(self, memo)

    @abc.abstractmethod
    def positions(self):
        """
        The aperture positions, as an array of (x, y) coordinates or a
        `~astropy.coordinates.SkyCoord`.
        """

    @cached_property
    def shape(self):
        """
        The shape of the instance.
        """
        if isinstance(self.positions, SkyCoord):
            return self.positions.shape

        return self.positions.shape[:-1]

    @cached_property
    def isscalar(self):
        """
        Whether the instance is scalar (i.e., a single position).
        """
        return self.shape == ()


# Subclasses get their names from __init_subclass__
Aperture._cached_properties = get_cached_property_names(Aperture)


class _RotatableApertureMixin:
    """
    Mixin class for apertures that have a rotation angle ``theta``.
    """

    @cached_property
    def _theta_rad(self):
        """
        The rotation angle in radians.

        This is a cached property so that it is invalidated together
        with the other cached properties when ``theta`` is reassigned.
        """
        return self.theta.to_value(u.radian)


class PixelAperture(Aperture):
    """
    Abstract base class for apertures defined in pixel coordinates.
    """

    # The class (if any) that opted in to the batch photometry driver
    # via the _enable_batch_photometry decorator. Instances use the
    # batch driver only when this is their own class
    _batch_photometry_class = None

    @cached_property
    def _default_patch_properties(self):
        """
        A dictionary of default matplotlib.patches.Patch properties.
        """
        mpl_params = {}

        # matplotlib.patches.Patch default is ``fill=True``
        mpl_params['fill'] = False

        return mpl_params

    @staticmethod
    def _translate_mask_method(method, subpixels):
        """
        Translate the mask method and subpixels parameters to the values
        used by the low-level `photutils.geometry` functions.

        Parameters
        ----------
        method : {'exact', 'center', 'subpixel'}
            The mask method.

        subpixels : int
            The number of subpixels for the 'subpixel' method.

        Returns
        -------
        use_exact : int
            Whether to use the exact method (1) or not (0).

        subpixels : int
            The number of subpixels per axis. It is 1 for the
            ``'exact'`` and ``'center'`` methods.
        """
        validate_mask_method(method, subpixels)

        if method == 'center':
            use_exact = 0
            subpixels = 1
        elif method == 'subpixel':
            use_exact = 0
        else:  # 'exact'
            use_exact = 1
            subpixels = 1

        return use_exact, subpixels

    @property
    @abc.abstractmethod
    def _xy_extents(self):
        """
        The (x, y) extents of the aperture measured from the center
        position.

        In other words, the (x, y) extents are half of the aperture
        minimal bounding box size in each dimension.
        """

    @property
    def _xy_bbox_offset(self):
        """
        The (x, y) offset of the bounding box center from ``positions``.

        This is zero for an aperture whose minimal bounding box is
        centered on ``positions``, which is the case for every aperture
        whose shape is symmetric about its position.
        """
        return 0.0, 0.0

    @cached_property
    def _positions(self):
        """
        The aperture positions, always as a 2D ndarray.
        """
        return np.atleast_2d(self.positions)

    @cached_property
    def _bbox_bounds(self):
        """
        The integer bounding-box bounds, as an ``(n_positions, 4)``
        array of ``(ixmin, ixmax, iymin, iymax)`` values.

        The bounds follow the same pixel-index arithmetic as
        `BoundingBox.from_float` (upper bounds exclusive), computed
        vectorized over the positions. Performance-sensitive consumers
        (e.g., `~photutils.aperture.ApertureStats`) use this array
        directly so that no per-position `BoundingBox` objects need to
        be created.
        """
        x_delta, y_delta = self._xy_extents
        off_x, off_y = self._xy_bbox_offset
        xmin = self._positions[:, 0] + off_x - x_delta
        xmax = self._positions[:, 0] + off_x + x_delta
        ymin = self._positions[:, 1] + off_y - y_delta
        ymax = self._positions[:, 1] + off_y + y_delta

        bounds = np.empty((self._positions.shape[0], 4), dtype=int)
        bounds[:, 0] = np.floor(xmin + 0.5)
        bounds[:, 1] = np.ceil(xmax + 0.5)
        bounds[:, 2] = np.floor(ymin + 0.5)
        bounds[:, 3] = np.ceil(ymax + 0.5)
        return bounds

    @cached_property
    def _bbox(self):
        """
        The minimal bounding box for the aperture, always as a list of
        `~photutils.aperture.BoundingBox` instances.
        """
        return [BoundingBox(ixmin=ixmin, ixmax=ixmax, iymin=iymin,
                            iymax=iymax)
                for ixmin, ixmax, iymin, iymax in self._bbox_bounds]

    @cached_property
    def bbox(self):
        """
        The minimal bounding box for the aperture.

        If the aperture is scalar then a single
        `~photutils.aperture.BoundingBox` is returned, otherwise a list
        of `~photutils.aperture.BoundingBox` is returned.
        """
        if self.isscalar:
            return self._bbox[0]

        return self._bbox

    @cached_property
    def _centered_edges(self):
        """
        A list of ``(xmin, xmax, ymin, ymax)`` tuples, one for each
        position, of the pixel edges after recentering the aperture at
        the origin.

        These pixel edges are used by the low-level `photutils.geometry`
        functions.
        """
        edges = []
        for position, bbox in zip(self._positions, self._bbox, strict=True):
            xmin = bbox.ixmin - 0.5 - position[0]
            xmax = bbox.ixmax - 0.5 - position[0]
            ymin = bbox.iymin - 0.5 - position[1]
            ymax = bbox.iymax - 0.5 - position[1]
            edges.append((xmin, xmax, ymin, ymax))

        return edges

    @property
    @abc.abstractmethod
    def area(self):
        """
        The exact geometric area of the aperture shape.

        Use the `area_overlap` method to return the area of overlap
        between the data and the aperture, taking into account the
        aperture mask method, masked data pixels (``mask`` keyword), and
        partial/no overlap of the aperture with the data.

        Returns
        -------
        area : float
            The aperture area.

        See Also
        --------
        area_overlap
        """

    @_update_method_subpixels_docstring
    def area_overlap(self, data, *, mask=None, method='exact', subpixels=5):
        # numpydoc ignore: PR01,PR02,PR04,PR07
        """
        Return the area of overlap between the data and the aperture.

        This method takes into account the aperture mask method, masked
        data pixels (``mask`` keyword), and partial/no overlap of the
        aperture with the data. In other words, it returns the area
        that is used to compute the aperture sum for the same inputs,
        provided that no nonfinite data values are masked and no
        segmentation masking is applied. This method takes neither into
        account.

        Use the `area` attribute for the exact analytical area of the
        aperture shape.

        Parameters
        ----------
        data : `~numpy.ndarray`, `~numpy.ma.MaskedArray`, \
                `~astropy.utils.masked.Masked`, or `~astropy.units.Quantity`
            A 2D array. If ``data`` is a `~numpy.ma.MaskedArray` or an
            `~astropy.utils.masked.Masked` array, its mask is combined
            with the input ``mask``.

        mask : array_like (bool), optional
            A boolean mask with the same shape as ``data`` where a
            `True` value indicates the corresponding element of ``data``
            is masked. Masked data are excluded from the area overlap.

        <method_subpixels_descriptions>

        Returns
        -------
        areas : float or `~numpy.ndarray`
            The area (in pixels**2) of overlap between the data and the
            aperture. A scalar aperture returns a float, otherwise a 1D
            array with one value per position. The value is NaN where
            the aperture does not overlap the data.

        See Also
        --------
        area
        """
        apermasks = self.to_mask(method=method, subpixels=subpixels)
        if self.isscalar:
            apermasks = (apermasks,)

        data, mask = split_masked_array(data, mask)
        validate_array(mask, 'mask', shape=data.shape)

        areas = []
        for apermask in apermasks:
            slc_large, slc_small = apermask.get_overlap_slices(data.shape)

            # If the aperture does not overlap the data, return np.nan
            if slc_large is None:
                area = np.nan
            else:
                aper_weights = apermask.data[slc_small]
                if mask is not None:
                    # Copy aper_weights before modifying it, because the
                    # slice above is a view.
                    aper_weights = aper_weights.copy()
                    aper_weights[mask[slc_large]] = 0.0
                area = np.sum(aper_weights)

            areas.append(area)

        areas = np.array(areas)
        if self.isscalar:
            return areas[0]

        return areas

    @_update_method_subpixels_docstring
    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def to_mask(self, method='exact', subpixels=5):
        """
        Return a mask for the aperture.

        Parameters
        ----------
        <method_subpixels_descriptions>

        Returns
        -------
        mask : `~photutils.aperture.ApertureMask` or list of \
                `~photutils.aperture.ApertureMask`
            A mask for the aperture. If the aperture is scalar then
            a single `~photutils.aperture.ApertureMask` is returned,
            otherwise a list of `~photutils.aperture.ApertureMask` is
            returned.
        """
        use_exact, subpixels = self._translate_mask_method(method, subpixels)

        masks = []
        for bbox, edges in zip(self._bbox, self._centered_edges, strict=True):
            ny, nx = bbox.shape
            overlap = self._compute_overlap(
                edges, nx, ny, use_exact, subpixels)
            masks.append(ApertureMask(overlap, bbox))

        if self.isscalar:
            return masks[0]

        return masks

    @abc.abstractmethod
    @_update_method_subpixels_docstring
    def _compute_overlap(self, edges, nx, ny, use_exact, subpixels):
        """
        Compute the overlap of the aperture for a single position.

        <compute_overlap_docs>
        """

    def _mask_photometry(self, data, *, error, mask, method, subpixels,
                         segmentation=None, labels=None,
                         mask_method='none', mask_nonfinite=False):
        """
        Perform aperture photometry using per-source aperture masks.

        This is the fallback code path for apertures or inputs that
        are not supported by the batch Cython driver, including
        the segmentation masking methods for such apertures. All
        of the built-in apertures opt in to the batch driver, so
        this path is reached only for an unsupported input (see
        `~photutils.aperture._common.batch_inputs_supported`) or
        for an `Aperture` subclass that is not decorated with
        ``_enable_batch_photometry``.

        Parameters
        ----------
        data : `~numpy.ndarray`
            The 2D array on which to perform photometry, with any units
            already stripped.

        error, mask, method, subpixels
            See `_photometry`. Any units must already be stripped from
            ``error``.

        segmentation, labels, mask_method : optional
            The validated segmentation array, per-aperture source
            labels, and masking method (see
            `~photutils.aperture._segmentation.process_segmentation_inputs`).

        mask_nonfinite : bool, optional
            Whether to mask nonfinite ``data`` values (matching
            `ApertureStats`) instead of leaving them in the computation,
            where they corrupt the sum (the 3.0.0 behavior, used by the
            legacy `aperture_photometry` function). In both cases, the
            nonfinite pixels are flagged as ``non_finite_data``.

        Returns
        -------
        aperture_sums, aperture_sum_errs, areas : `~numpy.ndarray`
            The aperture sums, errors, and total unmasked overlap areas.

        flag_counts : `~numpy.ndarray`
            The per-source pixel counts for the quality flags, with one
            row per source and the columns given by the ``FLAG_COL_*``
            constants in `photutils.aperture._batch_photometry`,
            with semantics identical to the batch driver (the
            ``FLAG_COL_BBOX_CLIPPED`` column is a candidate indicator
            resolved by the caller, and the nonfinite columns are 0/1
            indicators).

        overlap : `~numpy.ndarray` (bool)
            Whether the aperture bounding box overlaps the data.
        """
        apermasks = self.to_mask(method=method, subpixels=subpixels)
        if self.isscalar:
            apermasks = (apermasks,)

        positions = np.atleast_2d(self.positions)

        n_src = len(apermasks)
        aperture_sums = []
        aperture_sum_errs = []
        areas = []
        flag_counts = np.zeros((n_src, N_FLAG_COLS), dtype=np.intp)
        overlap = np.zeros(n_src, dtype=bool)
        with warnings.catch_warnings():
            # Ignore multiplication with nonfinite data values
            warnings.simplefilter('ignore', RuntimeWarning)

            for idx, apermask in enumerate(apermasks):
                (slc_large,
                 aper_weights,
                 pixel_mask) = apermask._get_overlap_cutouts(data.shape,
                                                             mask=mask)

                # No overlap of the aperture with the data
                if slc_large is None:
                    aperture_sums.append(np.nan)
                    aperture_sum_errs.append(np.nan)
                    areas.append(np.nan)
                    continue

                overlap[idx] = True
                weighted = aper_weights > 0
                w_in = np.count_nonzero(weighted)
                flag_counts[idx, FLAG_COL_N_PIXELS] = w_in
                flag_counts[idx, FLAG_COL_BBOX_CLIPPED] = (
                    aper_weights.shape != apermask.data.shape)
                if mask is not None:
                    flag_counts[idx, FLAG_COL_MASKED] = np.count_nonzero(
                        weighted & mask[slc_large])

                data_cutout = data[slc_large]
                error_cutout = None if error is None else error[slc_large]

                # Nonfinite ``data`` masking (used by the class
                # path). Flag the contributing nonfinite pixels, then
                # exclude them *before* the segmentation handling so
                # the segmentation counts and the 'correct' mirror
                # replacement never use nonfinite pixels, matching the
                # batch kernels (``mask_nonfinite``) and `ApertureStats`.
                # When ``mask_nonfinite`` is `False` (the legacy
                # function), the nonfinite pixels are left in the
                # computation so they corrupt the sum.
                nonfinite_data = ~np.isfinite(data_cutout)
                if mask_nonfinite:
                    flag_counts[idx, FLAG_COL_NONFINITE_DATA] = np.any(
                        nonfinite_data & pixel_mask)
                    pixel_mask = pixel_mask & ~nonfinite_data

                if segmentation is not None and mask_method != 'none':
                    segm_cutout = segmentation[slc_large]
                    base_mask = None if mask is None else mask[slc_large]
                    if mask_nonfinite:
                        # Fold the nonfinite pixels into the base mask
                        # so that nonfinite mirror pixels are treated
                        # as uncorrectable by the 'correct' method.
                        base_mask = (nonfinite_data if base_mask is None
                                     else base_mask | nonfinite_data)
                    cutout_xycen = (positions[idx, 0] - slc_large[1].start,
                                    positions[idx, 1] - slc_large[0].start)
                    (data_cutout, error_cutout, exclude,
                     affected) = make_segmentation_exclusion(
                        mask_method, segm_cutout, labels[idx],
                        data=data_cutout, error=error_cutout,
                        base_mask=base_mask, cutout_xycen=cutout_xycen)
                    flag_counts[idx, FLAG_COL_SEG] = np.count_nonzero(
                        affected & pixel_mask)
                    if mask_method == 'correct':
                        # In 'correct' mode, the excluded pixels are
                        # exactly the uncorrectable neighbor pixels
                        flag_counts[idx, FLAG_COL_UNCORRECTED] = (
                            np.count_nonzero(exclude & pixel_mask))
                    pixel_mask = pixel_mask & ~exclude

                flag_counts[idx, FLAG_COL_VALID] = np.count_nonzero(
                    pixel_mask)
                if not mask_nonfinite:
                    flag_counts[idx, FLAG_COL_NONFINITE_DATA] = np.any(
                        nonfinite_data & pixel_mask)
                if error is not None:
                    flag_counts[idx, FLAG_COL_NONFINITE_ERROR] = np.any(
                        ~np.isfinite(error_cutout) & pixel_mask)

                values = (data_cutout * aper_weights)[pixel_mask]
                aperture_sums.append(values.sum())
                areas.append(aper_weights[pixel_mask].sum())

                if error is not None:
                    variance = (error_cutout**2 * aper_weights**2)[pixel_mask]
                    aperture_sum_errs.append(np.sqrt(variance.sum()))
                else:
                    aperture_sum_errs.append(np.nan)

        return (np.array(aperture_sums), np.array(aperture_sum_errs),
                np.array(areas), flag_counts, overlap)

    def _batch_shape_params(self):
        """
        The aperture shape code and parameters for the batch Cython
        photometry driver.

        Returns
        -------
        spec : tuple or `None`
            A ``(shape_code, params)`` tuple, where
            ``shape_code`` is one of the shape codes defined in
            `photutils.aperture._batch_photometry` and ``params``
            is a tuple of the aperture shape parameters expected by
            `~photutils.aperture._batch_photometry.batch_aperture_sums`
            for that shape. `None` is returned if batch photometry is
            not supported for this aperture, in which case the slower
            mask-based code path is used.

        Notes
        -----
        The batch driver is used only for classes decorated with
        ``_enable_batch_photometry`` (see `_batch_photometry`). The
        opt-in does not propagate to subclasses, so a subclass must
        itself be decorated to use the batch code path.
        """
        return

    def _batch_photometry(self, data, *, error, mask, method, subpixels,
                          segmentation=None, labels=None,
                          mask_method='none', mask_nonfinite=False,
                          n_threads=1):
        """
        Perform aperture photometry using the batch Cython driver.

        The batch driver computes results that agree with the mask-based
        code path to within rounding, with identical flag counts, but
        without creating per-source mask arrays or making per-source
        Python calls.

        Parameters
        ----------
        data : `~numpy.ndarray`
            The 2D array on which to perform photometry, with any units
            already stripped.

        error, mask, method, subpixels
            See `_photometry`. Any units must already be stripped from
            ``error``.

        segmentation, labels, mask_method : optional
            The validated segmentation array, per-aperture source
            labels, and masking method (see
            `~photutils.aperture._segmentation.process_segmentation_inputs`).

        mask_nonfinite : bool, optional
            Whether to mask nonfinite ``data`` values (matching
            `ApertureStats`) instead of leaving them in the computation,
            where they corrupt the sum (the 3.0.0 behavior, used by the
            legacy `aperture_photometry` function). In both cases, the
            nonfinite pixels are flagged as ``non_finite_data``.

        n_threads : int, optional
            The number of threads to use to compute the aperture sums.
            When ``n_threads`` > 1, the aperture positions are divided
            into chunks that are processed concurrently. The per-source
            results are independent, so they are identical to the
            single-threaded computation. The per-image preprocessing
            (e.g., the mask plane) is computed once and shared read-only
            across the workers.

        Returns
        -------
        result : tuple of `~numpy.ndarray` or `None`
            A ``(aperture_sums, aperture_sum_errs, areas, flag_counts,
            overlap)`` tuple, or `None` if the batch driver does not
            support this aperture or these inputs (in which case
            the caller should use the mask-based code path). The
            ``flag_counts`` columns are given by the ``FLAG_COL_*``
            constants in `photutils.aperture._batch_photometry`. On this
            code path the ``FLAG_COL_BBOX_CLIPPED`` column is only a
            candidate indicator (bounding box clipped by a data edge)
            that the caller must resolve to the precise outside-weight
            test (see `_resolve_outside_weights`).
        """
        inputs = batch_driver_inputs(
            self, data, error=error, mask=mask, method=method,
            subpixels=subpixels, segmentation=segmentation, labels=labels,
            mask_method=mask_method)
        if inputs is None:
            return None
        positions = inputs.positions
        labels_arr = inputs.labels

        def run_sums(pos, src_labels):
            return batch_aperture_sums(
                inputs.data, inputs.error, inputs.mask, pos,
                inputs.shape_code, inputs.params, inputs.ext_x,
                inputs.ext_y, inputs.off_x, inputs.off_y, inputs.use_exact,
                inputs.subpixels, segmentation=inputs.segmentation,
                labels=src_labels, seg_method=inputs.seg_method,
                mask_nonfinite=int(mask_nonfinite))

        # The per-source outside-weight indicator of the driver is not
        # used here, because the aperture flags resolve the clipped
        # bounding boxes with ``_resolve_outside_weights``.
        n_chunks = min(n_threads, positions.shape[0])
        if n_chunks > 1:
            # Row slices of the C-contiguous positions and labels
            # arrays are themselves C-contiguous, so the chunks can be
            # passed directly to the Cython driver.
            pos_chunks = np.array_split(positions, n_chunks)
            if labels_arr is None:
                labels_chunks = [None] * n_chunks
            else:
                labels_chunks = np.array_split(labels_arr, n_chunks)
            with ThreadPoolExecutor(max_workers=n_chunks) as executor:
                results = list(executor.map(run_sums, pos_chunks,
                                            labels_chunks))
            sums = np.concatenate([result.sums for result in results])
            sum_var = np.concatenate([result.sum_vars for result in results])
            area = np.concatenate([result.areas for result in results])
            overlap = np.concatenate([result.overlap for result in results])
            fcounts = np.concatenate([result.flag_counts
                                      for result in results])
        else:
            result = run_sums(positions, labels_arr)
            sums = result.sums
            sum_var = result.sum_vars
            area = result.areas
            overlap = result.overlap
            fcounts = result.flag_counts

        if inputs.error is None:
            # Match the mask-based path, which returns an all-NaN error
            # array (with the same length as the fluxes) when error is
            # not input.
            errs = np.full(sums.shape, np.nan)
        else:
            errs = np.sqrt(sum_var)

        return sums, errs, area, fcounts, overlap

    @_update_method_subpixels_docstring
    def _photometry(self, data, *, error=None, mask=None, method='exact',
                    subpixels=5, segmentation_image=None, labels=None,
                    mask_method='none', mask_nonfinite=False, n_threads=1):
        # numpydoc ignore: PR01,PR02,PR04,PR07
        """
        Perform aperture photometry on the input data.

        Parameters
        ----------
        data : array_like or `~astropy.units.Quantity` instance
            The 2D array on which to perform photometry. ``data`` should
            be background subtracted. If ``data`` is a
            `~numpy.ma.MaskedArray` or an `~astropy.utils.masked.Masked`
            array, its mask is combined with the input ``mask``.

        error : array_like or `~astropy.units.Quantity`, optional
            The pixel-wise Gaussian 1-sigma errors of the input
            ``data``. ``error`` is assumed to include *all* sources
            of error, including the Poisson error of the sources (see
            `~photutils.utils.calc_total_error`). ``error`` must have
            the same shape as the input ``data``.

        mask : array_like (bool), optional
            A boolean mask with the same shape as ``data`` where a
            `True` value indicates the corresponding element of ``data``
            is masked. Masked data are excluded from all calculations.

        <method_subpixels_descriptions>

        <segmentation_descriptions>

        mask_nonfinite : bool, optional
            Whether to mask nonfinite ``data`` values (matching
            `ApertureStats`) instead of leaving them in the computation,
            where they corrupt the sum (the 3.0.0 behavior, used by the
            legacy `aperture_photometry` function). In both cases, the
            nonfinite pixels are flagged as ``non_finite_data``.

        n_threads : int, optional
            The number of threads to use to compute the aperture sums
            on the batch code path (see `_batch_photometry`). The
            mask-based code path is always serial.

        Returns
        -------
        result : `_ApertureResults`
            The aperture photometry results. It has the following
            attributes:

            - ``flux`` : `~numpy.ndarray` or `~astropy.units.Quantity`
              The sum within each aperture. The values are always
              float64, regardless of the input ``data`` dtype.

            - ``flux_err`` : `~numpy.ndarray` or `~astropy.units.Quantity`
              The errors on the sum within each aperture. The values
              are always float64, regardless of the input ``error``
              dtype.

            - ``area`` : `~astropy.units.Quantity`
              The total unmasked overlap area of each aperture (in
              ``pix**2``), taking into account the aperture mask method,
              masked data pixels, segmentation masking, and partial/no
              overlap of the aperture with the data. This is equivalent
              to `area_overlap` computed with the same inputs when
              no segmentation masking is applied and there are no
              nonfinite data values (`area_overlap` takes neither into
              account). The value is ``NaN`` where the aperture does not
              overlap the data.

            - ``flags`` : `~numpy.ndarray`
              The bitwise quality flags for each aperture. See
              `~photutils.aperture.decode_aperture_flags` for decoding
              flag values. The flags are:

              <flag_descriptions>
        """
        data = np.asanyarray(data)
        data, mask = split_masked_array(data, mask)
        validate_array(data, 'data')
        error = validate_array(error, 'error', shape=data.shape)
        validate_array(mask, 'mask', shape=data.shape)

        # Check Quantity inputs
        unit = {getattr(arr, 'unit', None) for arr in (data, error)
                if arr is not None}
        if len(unit) > 1:
            msg = ('If data or error has units, then they both must have '
                   'the same units')
            raise ValueError(msg)

        # Strip data and error units for performance
        unit = unit.pop()
        if unit is not None:
            unit = data.unit
            data = data.value

            if error is not None:
                error = error.value

        segmentation, labels = process_segmentation_inputs(
            segmentation_image, labels, mask_method,
            np.atleast_2d(self.positions), data.shape)

        result = self._batch_photometry(
            data, error=error, mask=mask, method=method, subpixels=subpixels,
            segmentation=segmentation, labels=labels,
            mask_method=mask_method, mask_nonfinite=mask_nonfinite,
            n_threads=n_threads)

        if result is not None:
            flux, flux_err, area, fcounts, overlap = result
        else:
            (flux, flux_err, area, fcounts, overlap) = self._mask_photometry(
                data, error=error, mask=mask, method=method,
                subpixels=subpixels, segmentation=segmentation,
                labels=labels, mask_method=mask_method,
                mask_nonfinite=mask_nonfinite)

        # Resolve the precise outside-weight test only for the sources
        # whose bounding box is clipped by a data edge
        candidates = fcounts[:, FLAG_COL_BBOX_CLIPPED].astype(bool)
        w_out = self._resolve_outside_weights(
            data.shape, method=method, subpixels=subpixels,
            candidates=candidates)
        flags = _counts_to_flag_bits(fcounts, overlap, w_out)

        # The results are undefined for an aperture with no weighted
        # pixel inside the data, including one whose bounding box
        # overlaps the data.
        no_overlap = (flags & APERTURE_FLAGS.NO_OVERLAP) != 0
        flux[no_overlap] = np.nan
        flux_err[no_overlap] = np.nan
        area[no_overlap] = np.nan

        # Apply units
        if unit is not None:
            flux <<= unit
            flux_err <<= unit

        # The area always has units of pix**2, regardless of whether
        # data/error have units (matches ApertureStats.sum_aper_area).
        area <<= (u.pix**2)

        return _ApertureResults(flux=flux, flux_err=flux_err, area=area,
                                flags=flags)

    @_update_method_subpixels_docstring
    @deprecated(since='3.1', alternative='AperturePhotometry', until='4.0')
    def do_photometry(self, data, error=None, mask=None, method='exact',
                      subpixels=5):
        # numpydoc ignore: PR01,PR02,PR04,PR07
        """
        Perform aperture photometry on the input data.

        Parameters
        ----------
        data : array_like or `~astropy.units.Quantity` instance
            The 2D array on which to perform photometry. ``data`` should
            be background subtracted. If ``data`` is a
            `~numpy.ma.MaskedArray` or an `~astropy.utils.masked.Masked`
            array, its mask is combined with the input ``mask``.

        error : array_like or `~astropy.units.Quantity`, optional
            The pixel-wise Gaussian 1-sigma errors of the input
            ``data``. ``error`` is assumed to include *all* sources
            of error, including the Poisson error of the sources (see
            `~photutils.utils.calc_total_error`). ``error`` must have
            the same shape as the input ``data``.

        mask : array_like (bool), optional
            A boolean mask with the same shape as ``data`` where a
            `True` value indicates the corresponding element of ``data``
            is masked. Masked data are excluded from all calculations.

        <method_subpixels_descriptions>

        Returns
        -------
        aperture_sums : `~numpy.ndarray` or `~astropy.units.Quantity`
            The sum within each aperture.

        aperture_sum_errs : `~numpy.ndarray` or `~astropy.units.Quantity`
            The errors on the sum within each aperture. The values are
            NaN if ``error`` is not input.
        """
        result = self._photometry(data, error=error, mask=mask,
                                  method=method, subpixels=subpixels)
        return result.flux, result.flux_err

    def _resolve_outside_weights(self, shape, *, method, subpixels,
                                 candidates):
        """
        Whether each aperture has nonzero mask weights outside the data.

        For the ``'exact'`` method the candidates are returned
        unchanged, because a clipped minimal bounding box always leaves
        part of the aperture outside the data. For the other methods the
        precise per-source test is evaluated (via per-source aperture
        masks) only for the candidate sources, i.e., those whose
        bounding box is clipped by a data edge. The result is `False`
        for all other sources. Interior sources are never candidates, so
        no aperture masks are built for them.

        Parameters
        ----------
        shape : tuple of int
            The shape of the data array.

        method, subpixels
            See `_photometry`.

        candidates : `~numpy.ndarray` (bool)
            Whether each aperture bounding box is clipped by a data
            edge.

        Returns
        -------
        w_out : `~numpy.ndarray` (bool)
            Whether each aperture has one or more pixels with nonzero
            aperture weight outside the data.
        """
        # For the 'exact' method the minimal bounding box is tight
        # (the aperture is tangent to each bbox side), so a bbox that
        # is clipped by a data edge always leaves a positive-area
        # portion of the aperture outside the data. The precise
        # outside-weight test therefore agrees exactly with the
        # bbox-clipped candidates, and no per-source aperture masks need
        # to be built.
        if method == 'exact':
            return candidates.copy()

        w_out = np.zeros(candidates.shape, dtype=bool)
        idx = np.flatnonzero(candidates)
        if idx.size == 0:
            return w_out

        sub = self if self.isscalar else self[idx]
        apermasks = sub.to_mask(method=method, subpixels=subpixels)
        if sub.isscalar:
            apermasks = [apermasks]

        for i, apermask in zip(idx, apermasks, strict=True):
            n_total = np.count_nonzero(apermask.data)
            slc_large, slc_small = apermask.get_overlap_slices(shape)
            if slc_large is None:
                w_out[i] = n_total > 0
            else:
                n_in = np.count_nonzero(apermask.data[slc_small])
                w_out[i] = n_total > n_in
        return w_out

    @staticmethod
    def _make_annulus_path(patch_inner, patch_outer):
        """
        Define a matplotlib annulus path from two patches.

        This preserves the cubic Bézier curves (CURVE4) of the aperture
        paths.
        """
        # matplotlib is an optional dependency
        import matplotlib.path as mpath

        path_inner = patch_inner.get_path()
        transform_inner = patch_inner.get_transform()
        path_inner = transform_inner.transform_path(path_inner)

        path_outer = patch_outer.get_path()
        transform_outer = patch_outer.get_transform()
        path_outer = transform_outer.transform_path(path_outer)

        verts_inner = path_inner.vertices[:-1][::-1]
        verts_inner = np.concatenate((verts_inner, [verts_inner[-1]]))

        verts = np.vstack((path_outer.vertices, verts_inner))
        codes = np.hstack((path_outer.codes, path_inner.codes))

        return mpath.Path(verts, codes)

    def _define_patch_params(self, *, origin=(0, 0), **kwargs):
        """
        Define the aperture patch position and set any default
        matplotlib patch keywords (e.g., ``fill=False``).

        Parameters
        ----------
        origin : array_like, optional
            The ``(x, y)`` pixel position of the ``(0, 0)`` pixel of the
            displayed image. The aperture positions are shifted by
            ``-origin``.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        xy_positions : `~numpy.ndarray`
            The aperture patch positions.

        patch_params : dict
            The matplotlib patch keywords, consisting of the default
            patch properties updated with ``kwargs``.
        """
        origin = validate_origin(origin)
        xy_positions = deepcopy(self._positions)
        xy_positions[:, 0] -= origin[0]
        xy_positions[:, 1] -= origin[1]

        patch_params = self._default_patch_properties.copy()
        patch_params.update(kwargs)

        return xy_positions, patch_params

    @abc.abstractmethod
    def _to_patch(self, *, origin=(0, 0), **kwargs):
        """
        Return a `~matplotlib.patches.Patch` for the aperture.

        Parameters
        ----------
        origin : array_like, optional
            The ``(x, y)`` pixel position of the ``(0, 0)`` pixel of the
            displayed image. The aperture positions are shifted by
            ``-origin``.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        patch : `~matplotlib.patches.Patch` or list of \
                `~matplotlib.patches.Patch`
            A patch for the aperture. If the aperture is scalar then a
            single `~matplotlib.patches.Patch` is returned, otherwise a
            list of `~matplotlib.patches.Patch` is returned.
        """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def plot(self, ax=None, origin=(0, 0), **kwargs):
        """
        Plot the aperture on a matplotlib `~matplotlib.axes.Axes`
        instance.

        Parameters
        ----------
        ax : `matplotlib.axes.Axes` or `None`, optional
            The matplotlib axes on which to plot. If `None`, then the
            current `~matplotlib.axes.Axes` instance is used.

        origin : array_like, optional
            The ``(x, y)`` pixel position of the ``(0, 0)`` pixel of the
            displayed image, in the same pixel frame as the aperture
            positions. The aperture positions are shifted by ``-origin``
            before plotting, which is useful when the displayed image is
            a cutout of a larger image. For a slice
            ``data[y0:y1, x0:x1]``, use ``(x0, y0)``. For a
            `~photutils.utils.CutoutImage`, use its ``xyorigin``
            attribute. For an `~astropy.nddata.Cutout2D`, use its
            ``origin_original`` attribute minus its ``origin_cutout``
            attribute. It must contain two finite real numbers, which do
            not need to be integers.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        patch : list of `~matplotlib.patches.Patch`
            A list of matplotlib patches for the plotted aperture. The
            patches can be used, for example, when adding a plot legend.
        """
        if ax is None:
            # matplotlib is an optional dependency
            import matplotlib.pyplot as plt

            ax = plt.gca()

        patches = self._to_patch(origin=origin, **kwargs)
        if self.isscalar:
            patches = [patches]

        for patch in patches:
            ax.add_patch(patch)

        return patches

    @abc.abstractmethod
    def to_sky(self, wcs):
        """
        Convert the aperture to a `SkyAperture` object defined in
        celestial coordinates.

        Parameters
        ----------
        wcs : WCS object
            A world coordinate system (WCS) transformation that
            supports the `astropy shared interface for WCS
            <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_
            (e.g., `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
            two-dimensional celestial WCS.

        Returns
        -------
        aperture : `SkyAperture` object
            A `SkyAperture` object.

        See Also
        --------
        SkyAperture.to_pixel
        """


class SkyAperture(Aperture):
    """
    Abstract base class for all apertures defined in celestial
    coordinates.
    """

    @abc.abstractmethod
    def to_pixel(self, wcs):
        """
        Convert the aperture to a `PixelAperture` object defined in
        pixel coordinates.

        Parameters
        ----------
        wcs : WCS object
            A world coordinate system (WCS) transformation that
            supports the `astropy shared interface for WCS
            <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_
            (e.g., `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
            two-dimensional celestial WCS.

        Returns
        -------
        aperture : `PixelAperture` object
            A `PixelAperture` object.

        See Also
        --------
        PixelAperture.to_sky
        """


def _aperture_metadata(aperture, *, index=''):
    """
    Return a dictionary of aperture metadata.

    Parameters
    ----------
    aperture : `Aperture`
        An aperture object.

    index : int or str, optional
        An index appended to the ``aperture`` prefix of each metadata
        key (e.g., ``aperture1_r`` for ``index=1``).

    Returns
    -------
    meta : dict
        A dictionary of aperture metadata. It holds the aperture class
        name and each aperture parameter except ``positions``.
    """
    params = aperture._params
    meta = {}
    meta[f'aperture{index}'] = aperture.__class__.__name__
    for param in params:
        if param != 'positions':
            meta[f'aperture{index}_{param}'] = getattr(aperture, param)
    return meta
