# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for storing parameters for the geometry of an ellipse.
"""

import inspect
import math
import numbers
import warnings
from functools import wraps

import astropy.units as u
import numpy as np
from astropy import log

from photutils.utils._deprecation import (deprecated, deprecated_attribute,
                                          deprecated_positional_kwargs,
                                          renamed_argument_message,
                                          warn_deprecated_attribute)
from photutils.utils.exceptions import PhotutilsDeprecationWarning

__all__ = ['EllipseGeometry']


def _format_float(value):
    """
    Format a float with 6 significant digits.

    A whole number keeps its decimal point (e.g., ``256.0``), so that it
    is distinguished from an integer.
    """
    text = f'{value:.6g}'
    if np.isfinite(value) and not any(char in text for char in '.e'):
        text += '.0'
    return text


def _format_repr_value(value):
    """
    Format a parameter value for a repr or str.

    Floats, including the value of a quantity, are rounded to 6
    significant digits, so that, e.g., an angle is shown as ``40.0
    deg``. Integers, booleans, and `None` use their str. Other values
    (e.g., strings) use their repr.
    """
    if isinstance(value, u.Quantity):
        return f'{_format_float(value.value)} {value.unit}'
    if isinstance(value, (bool, np.bool_, numbers.Integral)):
        return str(value)
    if isinstance(value, numbers.Real):
        return _format_float(value)
    if value is None:
        return 'None'
    return repr(value)


def _make_repr(instance, params):
    """
    Make the repr of an instance from (name, value) pairs.
    """
    params = ', '.join(f'{name}={_format_repr_value(value)}'
                       for name, value in params)
    return f'<{instance.__class__.__name__}({params})>'


def _make_str(instance, params):
    """
    Make the str of an instance from (name, value) pairs, with one
    parameter per line.
    """
    cls_name = f'{instance.__class__.__module__}.{instance.__class__.__name__}'
    params = '\n'.join(f'{name}: {_format_repr_value(value)}'
                       for name, value in params)
    return f'<{cls_name}>\n{params}'


# The first and second harmonic coefficients of the isophote fit, in
# the order returned by _fit_first_and_second_harmonics after the mean,
# and the ellipse parameter that each one corrects. The ``fix`` array of
# EllipseGeometry and the parameter correctors of the isophote fitter
# follow this order.
_HARMONIC_PARAMETERS = {'a1': 'center', 'b1': 'center',
                        'a2': 'orientation', 'b2': 'ellipticity'}

# The indices of the center, orientation, and ellipticity flags in the
# ``fix`` array.
_CENTER_INDICES = tuple(index for index, name
                        in enumerate(_HARMONIC_PARAMETERS.values())
                        if name == 'center')
_ORIENTATION_INDEX = list(_HARMONIC_PARAMETERS.values()).index('orientation')
_ELLIPTICITY_INDEX = list(_HARMONIC_PARAMETERS.values()).index('ellipticity')


def _make_fix_array(*, fix_center, fix_orientation, fix_ellipticity):
    """
    Make the array of fixed-parameter flags, in the order of the
    harmonic coefficients that correct the parameters.
    """
    fixed = {'center': fix_center, 'orientation': fix_orientation,
             'ellipticity': fix_ellipticity}
    return np.array([fixed[name] for name in _HARMONIC_PARAMETERS.values()])


# The radii of the two circular samples of the object centerer, as in
# the STSDAS ellipse task.
_CENTERER_RADII = (4.0, 8.0)


def _eccentric_anomaly(phi, eps):
    """
    Compute the eccentric anomaly of the point at polar angle ``phi``
    (radians) on an ellipse with ellipticity ``eps``.

    The area of the elliptical sector from polar angle 0 to ``phi``
    is the product of the eccentric anomaly and half the product of
    the semimajor and semiminor axis lengths. The result is continuous
    in ``phi`` and differs from it by less than pi / 2, so it can be
    used for any polar angle, including angles outside of [0, 2 pi].
    """
    anomaly = math.atan2(math.sin(phi), (1.0 - eps) * math.cos(phi))
    return phi + (anomaly - phi + math.pi) % (2.0 * math.pi) - math.pi


def _validate_orientation(value):
    """
    Raise a `TypeError` if an orientation is not a
    `~astropy.units.Quantity`.
    """
    if not isinstance(value, u.Quantity):
        msg = ('orientation must be an angular Quantity, e.g., '
               '30 * u.deg')
        raise TypeError(msg)


def _validate_sma(sma):
    """
    Raise a `ValueError` if a semimajor axis length is negative or not
    finite.
    """
    if not 0 <= sma < np.inf:  # also rejects NaN
        msg = f'sma must be finite and nonnegative, got {sma}'
        raise ValueError(msg)


# Remove in 4.0
def _legacy_orientation_rad(value):
    """
    Return an orientation in radians.

    The orientation is an angular `~astropy.units.Quantity` or a number
    in radians.
    """
    if isinstance(value, u.Quantity):
        return value.to_value(u.rad)
    return value


# Remove in 4.0
def _orientation_argument(old_name, *, warn_number, stacklevel=4):
    """
    Make a decorator that handles the ``orientation`` argument of a
    constructor.

    A number without units is accepted as radians only from the
    deprecated ``old_name`` keyword or as a positional argument, with a
    deprecation warning for the positional argument if ``warn_number``
    is `True`. A number given with the ``orientation`` keyword raises a
    `TypeError`.

    The ``old_name`` keyword is renamed here, rather than by the
    renamed-argument decorator, because that decorator passes it on
    as the ``orientation`` keyword, which can then no longer be told
    apart from a number given with the ``orientation`` keyword. This
    decorator must be placed inside the other argument decorators. The
    ``stacklevel`` of its warnings must count those decorators so that
    the warnings point to the caller. The default of 4 is for two outer
    decorators.
    """
    rename_msg = renamed_argument_message(old_name, 'orientation', '3.2',
                                          '4.0')
    number_msg = ('Passing the orientation as a number without units was '
                  'deprecated in version 3.2 and will be removed in '
                  'version 4.0. The number is interpreted as radians. Pass '
                  'an angular Quantity instead, e.g., value * u.rad.')

    def decorator(func):
        position = list(inspect.signature(func).parameters).index(
            'orientation')

        @wraps(func)
        def wrapper(*args, **kwargs):
            if old_name in kwargs:
                warnings.warn(rename_msg, PhotutilsDeprecationWarning,
                              stacklevel=stacklevel)
                if 'orientation' in kwargs or len(args) > position:
                    msg = (f'cannot specify both "{old_name}" and '
                           '"orientation".')
                    raise TypeError(msg)
                kwargs['orientation'] = kwargs.pop(old_name)
            elif 'orientation' in kwargs:
                _validate_orientation(kwargs['orientation'])
            elif (warn_number and len(args) > position
                  and not isinstance(args[position], u.Quantity)):
                warnings.warn(number_msg, PhotutilsDeprecationWarning,
                              stacklevel=stacklevel)
            return func(*args, **kwargs)

        return wrapper

    return decorator


# Remove in 4.0
# The renamed keywords of EllipseGeometry, as {old name: new name}
_RENAMED_KEYWORDS = {'x0': 'x_center', 'y0': 'y_center',
                     'eps': 'ellipticity'}

# The removed fit-setting keywords of EllipseGeometry, in their
# positional order, with the replacement keywords of the Ellipse fit
# methods
_FIT_SETTING_KEYWORDS = {'astep': 'step', 'linear_growth': 'linear_growth',
                         'fix_center': 'fix_center',
                         'fix_pa': 'fix_orientation',
                         'fix_eps': 'fix_ellipticity'}

# The number of positional parameters of EllipseGeometry.__init__,
# including self
_N_GEOMETRY_PARAMETERS = 6


def _fit_setting_message(name, kind):
    """
    Return the deprecation message for a fit setting of
    `~photutils.isophote.EllipseGeometry`.

    Parameters
    ----------
    name : str
        The deprecated keyword or attribute name.

    kind : {'keyword', 'attribute'}
        The kind of the deprecated name.

    Returns
    -------
    message : str
        The warning message.
    """
    new_name = _FIT_SETTING_KEYWORDS[name]
    return (f'The {name!r} {kind} of EllipseGeometry was deprecated in '
            'version 3.2 and will be removed in version 4.0. An '
            'EllipseGeometry describes only the ellipse. Use the '
            f'{new_name!r} keyword of Ellipse.fit_image or '
            'Ellipse.fit_isophote instead.')


# Remove in 4.0
def _geometry_arguments(func):
    """
    Decorate ``EllipseGeometry.__init__`` to handle its deprecated
    arguments.

    The renamed keywords are passed on with their new names. The
    removed fit-setting keywords, given by keyword or positionally
    after the orientation, are set on the new geometry after it is
    initialized. Each deprecated argument issues one deprecation
    warning that points to the caller. This decorator must be the
    outermost one.
    """
    setting_names = list(_FIT_SETTING_KEYWORDS)
    max_positional = _N_GEOMETRY_PARAMETERS + len(setting_names)

    @wraps(func)
    def wrapper(*args, **kwargs):
        for old_name, new_name in _RENAMED_KEYWORDS.items():
            if old_name in kwargs:
                msg = renamed_argument_message(old_name, new_name, '3.2',
                                               '4.0')
                warnings.warn(msg, PhotutilsDeprecationWarning,
                              stacklevel=2)
                if new_name in kwargs:
                    msg = (f'cannot specify both "{old_name}" and '
                           f'"{new_name}".')
                    raise TypeError(msg)
                kwargs[new_name] = kwargs.pop(old_name)

        if len(args) > max_positional:
            msg = (f'EllipseGeometry() takes at most {max_positional - 1} '
                   f'positional arguments but {len(args) - 1} were given')
            raise TypeError(msg)
        positional = args[_N_GEOMETRY_PARAMETERS:]
        fit_settings = dict(zip(setting_names, positional, strict=False))
        for name in fit_settings:
            if name in kwargs:
                msg = (f"EllipseGeometry() got multiple values for argument "
                       f"'{name}'")
                raise TypeError(msg)
        for name in setting_names:
            if name in kwargs:
                fit_settings[name] = kwargs.pop(name)
        for name in setting_names:
            if name in fit_settings:
                warnings.warn(_fit_setting_message(name, 'keyword'),
                              PhotutilsDeprecationWarning, stacklevel=2)

        func(*args[:_N_GEOMETRY_PARAMETERS], **kwargs)
        if fit_settings:
            geometry = args[0]
            geometry._set_fit_settings(
                **{_FIT_SETTING_KEYWORDS[name]: value
                   for name, value in fit_settings.items()})
            geometry._reset_sma_dependent_attributes()

    return wrapper


# Remove in 4.0
def _deprecated_fit_setting(name, private_name):
    """
    Make a property for a deprecated fit-setting attribute of
    `~photutils.isophote.EllipseGeometry`.

    Getting or setting the property issues a deprecation warning and
    forwards to the private attribute.
    """
    msg = _fit_setting_message(name, 'attribute')

    def getter(self):
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=2)
        return getattr(self, private_name)

    def setter(self, value):
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=2)
        setattr(self, private_name, value)

    new_name = _FIT_SETTING_KEYWORDS[name]
    doc = f"""
    .. deprecated:: 3.2
        Use the ``{new_name}`` keyword of
        `~photutils.isophote.Ellipse.fit_image` or
        `~photutils.isophote.Ellipse.fit_isophote` instead.
    """
    return property(getter, setter, doc=doc)


# Remove in 4.0
def _warn_deprecated_fix():
    msg = ("The 'fix' attribute of EllipseGeometry was deprecated in "
           'version 3.2 and will be removed in version 4.0. An '
           'EllipseGeometry describes only the ellipse. Use the '
           "'fix_center', 'fix_orientation', and 'fix_ellipticity' "
           'keywords of Ellipse.fit_image or Ellipse.fit_isophote '
           'instead.')
    warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=3)


# Remove in 4.0
def _deprecated_internal_attribute(name, description):
    """
    Make a property for a deprecated attribute that is internal to the
    fitter and has no replacement.

    Getting or setting the property issues a deprecation warning and
    forwards to the private attribute with the same name.
    """
    private_name = f'_{name}'
    msg = (f'The {name!r} attribute was deprecated in version 3.2. It is '
           'internal to the fitter and has no replacement. It will be '
           'removed in version 4.0.')

    def getter(self):
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=2)
        # The private attribute is not defined when sma is zero.
        try:
            return getattr(self, private_name)
        except AttributeError:
            error_msg = (f'{type(self).__name__!r} object has no attribute '
                         f'{name!r}')
            raise AttributeError(error_msg) from None

    def setter(self, value):
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=2)
        setattr(self, private_name, value)

    doc = f"""
    {description}

    .. deprecated:: 3.2
        This attribute is internal to the fitter and has no
        replacement.
    """
    return property(getter, setter, doc=doc)


class EllipseGeometry:
    r"""
    Class to describe the geometry of an ellipse.

    An `~photutils.isophote.EllipseGeometry` describes a single ellipse
    by its center, semimajor axis length, ellipticity, and orientation.
    It defines where an isophote fit starts, and each fitted
    `~photutils.isophote.Isophote` has one in its ``geometry``
    attribute. The fit settings, such as the step of the semimajor
    axis length and the fixed parameters, are keywords of
    :meth:`~photutils.isophote.Ellipse.fit_image` and
    :meth:`~photutils.isophote.Ellipse.fit_isophote`.

    The fit-setting keywords of this class (``astep``,
    ``linear_growth``, ``fix_center``, ``fix_pa``, and ``fix_eps``),
    given by keyword or positionally after ``orientation``, were
    deprecated in version 3.2 and will be removed in version 4.0. Use
    the ``step``, ``linear_growth``, ``fix_center``,
    ``fix_orientation``, and ``fix_ellipticity`` keywords of
    :meth:`~photutils.isophote.Ellipse.fit_image` or
    :meth:`~photutils.isophote.Ellipse.fit_isophote` instead.

    Parameters
    ----------
    x_center, y_center : float
        The center pixel coordinate of the ellipse.

        .. deprecated:: 3.2
            The ``x0`` and ``y0`` keywords are deprecated. Use
            ``x_center`` and ``y_center`` instead.

    sma : float
        The semimajor axis of the ellipse in pixels. It must be finite
        and nonnegative.

    ellipticity : float
        The ellipticity of the ellipse. The ellipticity is defined as

        .. math::

            \epsilon =  1  -  \frac{b}{a}

        where a and b are the lengths of the semimajor and semiminor
        axes, respectively. The ellipticity must be less than 1.

        .. deprecated:: 3.2
            The ``eps`` keyword is deprecated. Use ``ellipticity``
            instead.

    orientation : `~astropy.units.Quantity`
        The orientation of the semimajor axis as an angular
        `~astropy.units.Quantity` (e.g., ``30 * u.deg`` or an
        `~astropy.coordinates.Angle`), measured counterclockwise from
        the positive x axis of the image array. The ``orientation``
        attribute is a `~astropy.units.Quantity` in degrees. The fitted
        orientations are in the range of 0 to 180 degrees. When the
        orientations are near either end of the range, noise can make
        the solution jump back and forth between successive isophotes,
        by amounts close to 180 degrees.

        .. deprecated:: 3.2
            The ``pa`` keyword is deprecated. Use ``orientation``
            instead. A number without units is accepted as radians
            with the ``pa`` keyword.

        .. deprecated:: 3.2
            Passing the orientation as the fifth positional argument
            as a number without units is deprecated. The number is
            interpreted as radians. Pass an angular
            `~astropy.units.Quantity` instead (e.g., ``value * u.rad``).
            A number without units given with the ``orientation``
            keyword raises a `TypeError`.

    Attributes
    ----------
    x_center, y_center : float
        The center pixel coordinate of the ellipse.

    x0, y0 : float
        .. deprecated:: 3.2
            Use ``x_center`` and ``y_center`` instead.

    sma : float
        The semimajor axis of the ellipse in pixels.

    ellipticity : float
        The ellipticity of the ellipse.

    eps : float
        .. deprecated:: 3.2
            Use ``ellipticity`` instead.

    orientation : `~astropy.units.Quantity`
        The orientation of the semimajor axis in degrees, measured
        counterclockwise from the positive x axis of the image array.
        It must be set with an angular `~astropy.units.Quantity`.

    pa : float
        .. deprecated:: 3.2
            Use ``orientation`` instead. It is a float in radians.

    astep : float
        .. deprecated:: 3.2
            Use the ``step`` keyword of
            `~photutils.isophote.Ellipse.fit_image` or
            `~photutils.isophote.Ellipse.fit_isophote` instead.

    linear_growth : bool
        .. deprecated:: 3.2
            Use the ``linear_growth`` keyword of
            `~photutils.isophote.Ellipse.fit_image` or
            `~photutils.isophote.Ellipse.fit_isophote` instead.

    fix : 1D `~numpy.ndarray`
        .. deprecated:: 3.2
            Use the ``fix_center``, ``fix_orientation``, and
            ``fix_ellipticity`` keywords of
            `~photutils.isophote.Ellipse.fit_image` or
            `~photutils.isophote.Ellipse.fit_isophote` instead.

    sector_angular_width : float
        .. deprecated:: 3.2
            This attribute was internal to the fitter and has no
            replacement.

    initial_polar_angle : float
        .. deprecated:: 3.2
            This attribute was internal to the fitter and has no
            replacement.

    initial_polar_radius : float
        .. deprecated:: 3.2
            This attribute was internal to the fitter and has no
            replacement.

    Raises
    ------
    TypeError
        If ``orientation`` is given with the ``orientation`` keyword as
        a number without units, or if a number without units is
        assigned to the ``orientation`` attribute.

    ValueError
        If ``sma`` is negative or not finite.
    """

    @_geometry_arguments
    @_orientation_argument('pa', warn_number=True, stacklevel=3)
    def __init__(self, x_center, y_center, sma, ellipticity, orientation):
        self._initialize(x_center, y_center, sma, ellipticity,
                         _legacy_orientation_rad(orientation))

    def _repr_params(self):
        """
        Return the (name, value) pairs of the parameters that are shown
        by the repr and str.
        """
        names = ('x_center', 'y_center', 'sma', 'ellipticity', 'orientation')
        return [(name, getattr(self, name)) for name in names]

    def __repr__(self):
        return _make_repr(self, self._repr_params())

    def __str__(self):
        return _make_str(self, self._repr_params())

    @classmethod
    def _from_radians(cls, x_center, y_center, sma, ellipticity,
                      orientation, **kwargs):
        """
        Make a geometry with the orientation given as a number in
        radians.

        This is the constructor for the internal code. It issues no
        warning and does not convert the orientation.
        """
        geometry = cls.__new__(cls)
        geometry._initialize(x_center, y_center, sma, ellipticity,
                             orientation, **kwargs)
        return geometry

    def _initialize(self, x_center, y_center, sma, ellipticity,
                    orientation, *, step=0.1, linear_growth=False,
                    fix_center=False, fix_orientation=False,
                    fix_ellipticity=False):
        """
        Set the attributes of a new geometry, with the orientation in
        radians.
        """
        _validate_sma(sma)
        self.x_center = x_center
        self.y_center = y_center
        self.sma = sma
        self.ellipticity = ellipticity
        self._orientation_rad = orientation

        self._set_fit_settings(step=step, linear_growth=linear_growth,
                               fix_center=fix_center,
                               fix_orientation=fix_orientation,
                               fix_ellipticity=fix_ellipticity)

        # Limits for sector angular width
        self._phi_min = 0.05
        self._phi_max = 0.2

        self._reset_sma_dependent_attributes()

    def _set_fit_settings(self, *, step=0.1, linear_growth=False,
                          fix_center=False, fix_orientation=False,
                          fix_ellipticity=False):
        """
        Set the fit settings.

        The fit settings are private. The Ellipse fit methods set them,
        and they are kept with the geometry of each fitted isophote.
        The attributes that depend on the semimajor axis length are not
        reset.
        """
        self._step = step
        self._linear_growth = linear_growth

        # Fixed parameters are flagged in here, in the order of the
        # harmonic coefficients that correct them.
        self._fix = _make_fix_array(fix_center=fix_center,
                                    fix_orientation=fix_orientation,
                                    fix_ellipticity=fix_ellipticity)

    @property
    def orientation(self):
        """
        The orientation of the semimajor axis as an angular
        `~astropy.units.Quantity` in degrees.

        The angle is measured counterclockwise from the positive x axis
        of the image array. It must be set with an angular
        `~astropy.units.Quantity`.
        """
        return np.rad2deg(self._orientation_rad) << u.deg

    @orientation.setter
    def orientation(self, value):  # numpydoc ignore=GL08
        # The internal code uses the orientation as a float in radians.
        _validate_orientation(value)
        self._orientation_rad = value.to_value(u.rad)

    # Remove in 4.0
    @property
    def fix(self):
        """
        The array of fixed-parameter flags for the center (the first
        two elements), the orientation, and the ellipticity.

        .. deprecated:: 3.2
            Use the ``fix_center``, ``fix_orientation``, and
            ``fix_ellipticity`` keywords of
            `~photutils.isophote.Ellipse.fit_image` or
            `~photutils.isophote.Ellipse.fit_isophote` instead.
        """
        _warn_deprecated_fix()
        return self._fix

    @fix.setter
    def fix(self, value):  # numpydoc ignore=GL08
        _warn_deprecated_fix()
        self._fix = value

    # Remove in 4.0
    sector_angular_width = _deprecated_internal_attribute(
        'sector_angular_width',
        'The angular width (radians) of the integration sectors.')
    initial_polar_angle = _deprecated_internal_attribute(
        'initial_polar_angle',
        'The polar angle (radians) of the first sample point.')
    initial_polar_radius = _deprecated_internal_attribute(
        'initial_polar_radius',
        'The radius (pixels) of the ellipse at the initial polar angle.')

    # Remove in 4.0
    x0 = deprecated_attribute('x0', 'x_center', '3.2', until='4.0')
    y0 = deprecated_attribute('y0', 'y_center', '3.2', until='4.0')
    eps = deprecated_attribute('eps', 'ellipticity', '3.2', until='4.0')
    astep = _deprecated_fit_setting('astep', '_step')
    linear_growth = _deprecated_fit_setting('linear_growth',
                                            '_linear_growth')

    # Remove in 4.0
    @property
    def pa(self):
        """
        The orientation of the semimajor axis as a float in radians.

        .. deprecated:: 3.2
            Use ``orientation`` instead.
        """
        warn_deprecated_attribute('pa', 'orientation', since='3.2',
                                  until='4.0')
        return self._orientation_rad

    @pa.setter
    def pa(self, value):  # numpydoc ignore=GL08
        warn_deprecated_attribute('pa', 'orientation', since='3.2',
                                  until='4.0')
        self._orientation_rad = _legacy_orientation_rad(value)

    def _reset_sma_dependent_attributes(self):
        """
        Reset attributes derived from the current semimajor axis length.
        """
        # Variables used in the calculation of the sector angular width
        sma1, sma2 = self._bounding_ellipses()
        inner_sma = min((sma2 - sma1), 3.0)
        self._area_factor = (sma2 - sma1) * inner_sma

        for attr in ('_sector_angular_width', '_initial_polar_angle',
                     '_initial_polar_radius'):
            if hasattr(self, attr):
                delattr(self, attr)

        # The sma can eventually be zero.
        if self.sma > 0.0:
            self._sector_angular_width = max(
                min((inner_sma / self.sma), self._phi_max), self._phi_min)
            self._initial_polar_angle = self._sector_angular_width / 2.0
            self._initial_polar_radius = self.radius(
                self._initial_polar_angle)

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def find_center(self, image, threshold=1.0, verbose=True):
        """
        Find the center of a galaxy.

        If the algorithm is successful, the (x, y) coordinates of this
        `~photutils.isophote.EllipseGeometry` instance (i.e., the
        ``x_center`` and ``y_center`` attributes) will be modified.

        The isophote fit algorithm requires an initial guess for the
        galaxy center (x, y) coordinates and these coordinates must be
        close to the actual galaxy center for the isophote fit to work.
        This method can provide an initial guess for the galaxy center
        coordinates. See the **Notes** section below for more details.

        Parameters
        ----------
        image : 2D `~numpy.ndarray`
            The image array. Masked pixels (if ``image`` is a
            `~numpy.ma.MaskedArray`) and nonfinite (NaN or infinity)
            values are excluded.

        threshold : float, optional
            The centerer threshold. To turn off the centerer, set this
            to `numpy.inf`. The default is 1.0, as in the STSDAS
            ``ellipse`` task.

        verbose : bool, optional
            Whether to log object centering information at the INFO
            level. The default is `True`.

        Notes
        -----
        The centerer function scans an 11x11 window centered on the
        ``x_center`` and ``y_center`` coordinates of this instance
        (truncated to whole pixels). If any of the ``x_center`` and
        ``y_center`` coordinates are `None` or outside of the image,
        the window is centered on the
        center of the input image frame instead, at x = ``shape[1] / 2``
        and y = ``shape[0] / 2``, where ``shape`` is the image shape.
        If the center acquisition is successful, the
        `~photutils.isophote.EllipseGeometry` instance is modified in
        place to reflect the solution of the object centerer algorithm.
        Otherwise, the (x, y) coordinates are not changed, including
        coordinates that are `None` or outside of the image.

        As in the STSDAS ``ellipse`` task, the image is sampled with
        bilinear interpolation along two concentric circles, with radii
        of 4 and 8 pixels, at each position. The figure of merit is the
        difference between the mean intensities along the inner and
        outer circles, divided by the quadrature sum of their sample
        standard deviations. The position with the largest figure of
        merit is accepted if that value exceeds ``threshold``. The new
        center is a whole-pixel position.

        Only the window positions inside the image are scanned. Near
        the image edges, only the sampled points inside the image are
        used to compute the figure of merit.

        In some cases the object centerer algorithm may fail even though
        there is enough signal-to-noise to start a fit (e.g., objects
        with very high ellipticity). In those cases, the centerer can
        be made to accept a weaker detection by decreasing the value
        of the ``threshold`` parameter. The figure of merit is akin
        to a signal-to-noise ratio. It has no upper limit, so the
        centerer is shut off entirely only by setting the threshold to
        `numpy.inf`.
        """
        self.centerer_threshold = threshold

        # The sample module imports this module, so it is imported here
        # to avoid a circular import.
        from photutils.isophote.sample import EllipseSample, _sample_std

        # Check if center coordinates point to somewhere inside the frame.
        # If not, set them to frame center.
        shape = image.shape
        _x0 = self.x_center
        _y0 = self.y_center
        if (_x0 is None or _x0 < 0 or _x0 >= shape[1] or _y0 is None
                or _y0 < 0 or _y0 >= shape[0]):
            _x0 = shape[1] / 2
            _y0 = shape[0] / 2

        max_fom = -np.inf
        max_i = 0
        max_j = 0

        # Scan all positions inside window that are inside the image.
        window_half_size = 5
        i_range = range(max(int(_x0 - window_half_size), 0),
                        min(int(_x0 + window_half_size), shape[1] - 1) + 1)
        j_range = range(max(int(_y0 - window_half_size), 0),
                        min(int(_y0 + window_half_size), shape[0] - 1) + 1)
        for i in i_range:
            for j in j_range:
                # The mean and standard deviation of the bilinear
                # samples along two concentric circles. Points that
                # are outside the image or near masked or nonfinite
                # pixels are not sampled.
                means = []
                stds = []
                for radius in _CENTERER_RADII:
                    sample = EllipseSample._from_radians(
                        image, radius, x_center=float(i), y_center=float(j),
                        ellipticity=0.0, orientation=0.0)
                    intensities = sample.extract()[2]
                    if len(intensities) == 0:
                        break
                    means.append(np.mean(intensities))
                    stds.append(np.nan_to_num(_sample_std(intensities)))
                else:
                    stddev = np.hypot(*stds)

                    # As in the STSDAS ellipse task, a position without
                    # any scatter (e.g., in a flat image), where the
                    # figure of merit is not defined, is skipped. A
                    # scatter at the level of rounding errors of the
                    # bilinear interpolation counts as no scatter.
                    tolerance = 8 * np.finfo(float).eps * max(
                        abs(means[0]), abs(means[1]))
                    if not stddev > tolerance:
                        continue
                    fom = (means[0] - means[1]) / stddev
                    if fom > max_fom:
                        max_fom = fom
                        max_i = i
                        max_j = j

        # Figure of merit > threshold: update geometry with new coordinates.
        if max_fom > threshold:
            self.x_center = float(max_i)
            self.y_center = float(max_j)

            if verbose:
                log.info(f'Found center at x_center = {self.x_center:5.1f}, '
                         f'y_center = {self.y_center:5.1f}')
        elif verbose:
            log.info('Result is below the threshold. Keeping the '
                     'original coordinates.')

    def radius(self, angle):
        """
        Calculate the polar radius for a given polar angle.

        Parameters
        ----------
        angle : float or `~numpy.ndarray`
            The polar angle(s) (radians), measured from the semimajor
            axis.

        Returns
        -------
        radius : float or `~numpy.ndarray`
            The polar radius (pixels).
        """
        return (self.sma * (1.0 - self.ellipticity)
                / np.sqrt(((1.0 - self.ellipticity) * np.cos(angle))**2
                          + (np.sin(angle))**2))

    def _initialize_sector_geometry(self, phi):
        """
        Initialize geometry attributes associated with an elliptical
        sector at the given polar angle ``phi``.

        The sector spans the angular width stored in the
        ``_sector_angular_width`` attribute, centered on ``phi``. This
        method computes:

        * the four vertices that define the elliptical sector on the
          pixel array

        * the sector area (saved in the ``sector_area`` attribute)

        * the angular width of the next sector, computed from this
          sector's radii so that the sectors have roughly constant area
          (saved in the ``_sector_angular_width`` attribute)

        Parameters
        ----------
        phi : float
            The polar angle (radians) where the sector is located.

        Returns
        -------
        x, y : tuple of 4 floats
            The x and y coordinates of each vertex.
        """
        # These polar radii bound the region between the inner
        # and outer ellipses that define the sector.
        sma1, sma2 = self._bounding_ellipses()
        eps_ = 1.0 - self.ellipticity

        # Polar vector at one side of the elliptical sector
        self._phi1 = phi - self._sector_angular_width / 2.0
        r1 = (sma1 * eps_ / math.sqrt((eps_ * math.cos(self._phi1))**2
                                      + (math.sin(self._phi1))**2))
        r2 = (sma2 * eps_ / math.sqrt((eps_ * math.cos(self._phi1))**2
                                      + (math.sin(self._phi1))**2))

        # Polar vector at the other side of the elliptical sector
        self._phi2 = phi + self._sector_angular_width / 2.0
        r3 = (sma2 * eps_ / math.sqrt((eps_ * math.cos(self._phi2))**2
                                      + (math.sin(self._phi2))**2))

        r4 = (sma1 * eps_ / math.sqrt((eps_ * math.cos(self._phi2))**2
                                      + (math.sin(self._phi2))**2))

        # Sector area. The two bounding ellipses have the same
        # eccentric anomalies at the sector limits.
        delta_anomaly = (
            _eccentric_anomaly(self._phi2, self.ellipticity)
            - _eccentric_anomaly(self._phi1, self.ellipticity))
        self.sector_area = (eps_ * (sma2**2 - sma1**2) / 2.0
                            * delta_anomaly)

        # Angular width of sector. It is calculated such that the sectors
        # come out with roughly constant area along the ellipse. The
        # width tends to infinity as the inner radius tends to zero.
        if r4 == 0:
            self._sector_angular_width = self._phi_max
        else:
            self._sector_angular_width = max(
                min((self._area_factor / (r3 - r4) / r4), self._phi_max),
                self._phi_min)

        # Compute the 4 vertices that define the elliptical sector. The
        # vertices are labeled in counterclockwise sequence. They are
        # computed with scalar math because this method is called for
        # every sector of every sample.
        angle1 = self._phi1 + self._orientation_rad
        angle2 = self._phi2 + self._orientation_rad
        cos1 = math.cos(angle1)
        sin1 = math.sin(angle1)
        cos2 = math.cos(angle2)
        sin2 = math.sin(angle2)
        x_center = self.x_center
        y_center = self.y_center
        vertex_x = (r1 * cos1 + x_center, r2 * cos1 + x_center,
                    r4 * cos2 + x_center, r3 * cos2 + x_center)
        vertex_y = (r1 * sin1 + y_center, r2 * sin1 + y_center,
                    r4 * sin2 + y_center, r3 * sin2 + y_center)

        return vertex_x, vertex_y

    def _bounding_ellipses(self):
        """
        Compute the semimajor axis lengths of the two ellipses that
        bound the annulus where integrations take place.

        The two lengths are ``sma`` minus and plus half of the annulus
        width, which is ``step`` pixels if ``linear_growth`` is `True`
        or ``sma * step`` pixels otherwise.

        Returns
        -------
        sma1, sma2 : float
            The smaller and larger values of semimajor axis length that
            define the annulus bounding ellipses. The smaller value is
            never negative.
        """
        if self._linear_growth:
            a1 = self.sma - self._step / 2.0
            a2 = self.sma + self._step / 2.0
        else:
            a1 = self.sma * (1.0 - self._step / 2.0)
            a2 = self.sma * (1.0 + self._step / 2.0)

        # The annulus extends to the center if the step is larger than
        # twice the semimajor axis length.
        return max(a1, 0.0), a2

    def _polar_angle_sector_limits(self):
        """
        Return the two polar angles that bound the sector.

        The two bounding polar angles become available only after
        calling the ``_initialize_sector_geometry`` method.

        Returns
        -------
        phi1, phi2 : float
            The smaller and larger values of polar angle that bound the
            current sector.
        """
        return self._phi1, self._phi2

    def to_aperture(self):
        """
        Return the ellipse as an
        `~photutils.aperture.EllipticalAperture`.

        The aperture can be used to plot the ellipse with its
        :meth:`~photutils.aperture.EllipticalAperture.plot` method.

        Returns
        -------
        aperture : `~photutils.aperture.EllipticalAperture`
            The aperture with the center, semimajor axis length,
            ellipticity, and orientation of this geometry.

        Raises
        ------
        ValueError
            If the semimajor axis length is not positive or the
            ellipticity is 1 or larger.

        Examples
        --------
        >>> import astropy.units as u
        >>> from photutils.isophote import EllipseGeometry
        >>> geometry = EllipseGeometry(x_center=75, y_center=75, sma=20,
        ...                            ellipticity=0.5,
        ...                            orientation=20.0 * u.deg)
        >>> geometry.to_aperture()
        <EllipticalAperture([75., 75.], a=20.0, b=10.0, theta=20.0 deg)>
        """
        # This import is slow because it loads the aperture subpackage
        from photutils.aperture import EllipticalAperture

        if not self.sma > 0 or not self.ellipticity < 1:
            msg = ('An aperture can be made only for an ellipse with a '
                   'positive semimajor axis length and an ellipticity '
                   'smaller than 1')
            raise ValueError(msg)

        return EllipticalAperture((self.x_center, self.y_center), self.sma,
                                  self.sma * (1.0 - self.ellipticity),
                                  theta=self.orientation)

    def to_polar(self, x, y):
        r"""
        Return the radius and polar angle in the ellipse coordinate
        system given (x, y) pixel image coordinates.

        This method takes care of the different definitions for
        orientation (:math:`\theta`) and polar angle (:math:`\phi`):

        .. math::

            -2 \pi < \theta < 2 \pi

            0 \leq \phi < 2 \pi

        Note that radius can be anything. The solution is not tied to
        the semimajor axis length, but to the center position and
        orientation.

        Parameters
        ----------
        x, y : float or array_like
            The (x, y) image coordinates.

        Returns
        -------
        radius, angle : float or 2D `~numpy.ndarray`
            The distance (pixels) from the ellipse center and the polar
            angle (radians) measured counterclockwise from the semimajor
            axis. Python int and float inputs (including
            `numpy.float64`) return floats. Other inputs return arrays
            of at least two dimensions.
        """
        # We split in between a scalar version and a
        # vectorized version. This is necessary for
        # now so we don't pay a heavy speed penalty
        # that is incurred when using vectorized code.

        # The split in two separate functions helps in
        # the profiling analysis. Most of the time is
        # spent in the scalar function.
        if isinstance(x, (int, float)):
            return self._to_polar_scalar(x, y)

        return self._to_polar_vectorized(x, y)

    def _to_polar_scalar(self, x, y):
        x1 = x - self.x_center
        y1 = y - self.y_center

        radius = x1**2 + y1**2
        if radius > 0.0:
            radius = math.sqrt(radius)
            angle = math.asin(abs(y1) / radius)
        else:
            radius = 0.0
            angle = 1.0

        if x1 >= 0.0 and y1 < 0.0:
            angle = 2 * np.pi - angle
        elif x1 < 0.0 and y1 >= 0.0:
            angle = np.pi - angle
        elif x1 < 0.0 and y1 < 0.0:
            angle = np.pi + angle

        orientation = self._orientation_rad
        if orientation < 0.0:
            orientation += 2 * np.pi
        angle = angle - orientation
        if angle < 0.0:
            angle = angle + 2 * np.pi

        return radius, angle

    def _to_polar_vectorized(self, x, y):
        # Integer coordinates and centers would truncate the radii.
        x1 = np.atleast_2d(x).astype(float) - self.x_center
        y1 = np.atleast_2d(y).astype(float) - self.y_center

        radius = x1**2 + y1**2
        angle = np.ones(radius.shape)

        imask = (radius > 0.0)
        radius[imask] = np.sqrt(radius[imask])
        angle[imask] = np.arcsin(np.abs(y1[imask]) / radius[imask])
        radius[~imask] = 0.0
        angle[~imask] = 1.0

        idx = (x1 >= 0.0) & (y1 < 0.0)
        angle[idx] = 2 * np.pi - angle[idx]
        idx = (x1 < 0.0) & (y1 >= 0.0)
        angle[idx] = np.pi - angle[idx]
        idx = (x1 < 0.0) & (y1 < 0.0)
        angle[idx] = np.pi + angle[idx]

        orientation = self._orientation_rad
        if orientation < 0.0:
            orientation += 2 * np.pi
        angle = angle - orientation
        angle[angle < 0] += 2 * np.pi

        return radius, angle

    def _update_sma(self, step):
        """
        Calculate an updated value for the semimajor axis, given the
        current value and the step value.

        The step value must be managed by the caller to support both
        modes: grow outwards and shrink inwards.

        The new value is ``sma + step`` if ``linear_growth`` is `True`
        or ``sma * (1 + step)`` otherwise. The ``sma`` attribute is not
        modified.

        Parameters
        ----------
        step : float
            The step value.

        Returns
        -------
        sma : float
            The new semimajor axis length.
        """
        if self._linear_growth:
            sma = self.sma + step
        else:
            sma = self.sma * (1.0 + step)
        return sma

    def _reset_sma(self, step):
        """
        Compute the semimajor axis length and the step value that
        reverse the direction of growth, from outwards to inwards.

        The new values are ``sma - step`` and ``-step`` if
        ``linear_growth`` is `True`, or ``sma / (1 + step)`` and
        ``1 / (1 + step) - 1`` otherwise. The geometry is not modified.

        Parameters
        ----------
        step : float
            The current step value.

        Returns
        -------
        sma, new_step : float
            The new semimajor axis length and the new step value to
            initiate the shrinking of the semimajor axis length. This is
            the step value that should be used when calling the
            ``_update_sma`` method.
        """
        if self._linear_growth:
            sma = self.sma - step
            step = -step
        else:
            aux = 1.0 / (1.0 + step)
            sma = self.sma * aux
            step = aux - 1.0

        return sma, step

    # Remove in 4.0
    @deprecated('3.2', until='4.0')
    def initialize_sector_geometry(self, phi):
        """
        Initialize the geometry of an elliptical sector.

        Parameters
        ----------
        phi : float
            The polar angle (radians) where the sector is located.

        Returns
        -------
        x, y : 1D `~numpy.ndarray`
            The x and y coordinates of each vertex as 1D arrays.
        """
        vertex_x, vertex_y = self._initialize_sector_geometry(phi)
        return np.array(vertex_x), np.array(vertex_y)

    # Remove in 4.0
    @deprecated('3.2', until='4.0')
    def polar_angle_sector_limits(self):
        """
        Return the two polar angles that bound the sector.

        Returns
        -------
        phi1, phi2 : float
            The smaller and larger values of polar angle.
        """
        return self._polar_angle_sector_limits()

    # Remove in 4.0
    @deprecated('3.2', until='4.0')
    def bounding_ellipses(self):
        """
        Compute the semimajor axis lengths of the annulus bounds.

        Returns
        -------
        sma1, sma2 : float
            The smaller and larger semimajor axis lengths.
        """
        return self._bounding_ellipses()

    # Remove in 4.0
    @deprecated('3.2', until='4.0')
    def update_sma(self, step):
        """
        Calculate an updated value for the semimajor axis.

        Parameters
        ----------
        step : float
            The step value.

        Returns
        -------
        sma : float
            The new semimajor axis length.
        """
        return self._update_sma(step)

    # Remove in 4.0
    @deprecated('3.2', until='4.0')
    def reset_sma(self, step):
        """
        Compute the semimajor axis length and step that reverse the
        direction of growth.

        Parameters
        ----------
        step : float
            The current step value.

        Returns
        -------
        sma, new_step : float
            The new semimajor axis length and the new step value.
        """
        return self._reset_sma(step)
