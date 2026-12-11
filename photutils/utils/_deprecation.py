# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for deprecating functions, arguments, attributes, and table
column names.

The table tools create new table objects from raw data, rather than
modifying existing tables.

The primary function, ``create_deprecated_table_from_data``, handles
the data renaming and constructs an instance of a custom ``Table`` or
``QTable`` subclass that correctly handles all deprecated name access.

Note that standalone Astropy functions like ``join`` inspect
``colnames`` directly and do not trigger the deprecation mapping. Users
must use the new column names when calling such functions.
"""

import inspect
import sys
import warnings
from copy import deepcopy
from functools import wraps

import astropy.units as u
import numpy as np
from astropy.table import QTable, Table
from astropy.utils.decorators import deprecated as astropy_deprecated
from astropy.utils.decorators import (
    deprecated_renamed_argument as astropy_deprecated_renamed_argument)

from photutils._future_column_names import get_future_column_names
from photutils.utils.exceptions import PhotutilsDeprecationWarning


def deprecated(since, *, alternative=None, until=None, obj_type=None):
    """
    Decorator to mark a function, method, or class as deprecated.

    This is a wrapper around `astropy.utils.decorators.deprecated` that
    allows for an optional ``until`` parameter to specify when the
    deprecated functionality will be removed. The warning message names
    the deprecated object by its qualified name (e.g.,
    ``'EllipseGeometry.update_sma'``) and includes the deprecation
    version, the alternative if one is given, and the removal version.

    Parameters
    ----------
    since : str or int
        The version in which the function or method was deprecated.

    alternative : str or None, optional
        An optional string describing an alternative function or method
        to use instead of the deprecated one. If `None`, no alternative
        is mentioned in the warning message.

    until : str or int, optional
        The version in which the deprecated functionality will be removed.
        If `None`, the warning message says that it will be removed in a
        future version.

    obj_type : str or None, optional
        The type of the deprecated object in the warning message, e.g.,
        ``'attribute'`` for the getter of a property. If `None`, it is
        ``'class'``, ``'method'``, or ``'function'``.

    Returns
    -------
    decorator : function
        A decorator function that can be applied to any function, method,
        or class to mark it as deprecated.
    """
    remove_version = ('a future version' if until is None
                      else f'version {until}')
    use = '' if alternative is None else ' Use {alternative} instead.'

    # The message in the docstring note does not name the object.
    doc_message = (f'This function was deprecated in version {since} and '
                   f'will be removed in {remove_version}.')
    if alternative is not None:
        doc_message += f' Use {alternative} instead.'

    def decorator(obj):  # numpydoc ignore=GL08
        func = getattr(obj, '__func__', obj)
        # Drop the enclosing scopes of an object defined in a function.
        name = func.__qualname__.rpartition('<locals>.')[2]
        if obj_type is not None:
            type_name = obj_type
        elif isinstance(obj, type):
            type_name = 'class'
        elif '.' in name:
            type_name = 'method'
        else:
            type_name = 'function'

        # The name and the alternative are inserted by the format fields
        # of the astropy decorator.
        message = (f"The '{{func}}' {{obj_type}} was deprecated in version "
                   f'{since}.{use} It will be removed in {remove_version}.')
        result = astropy_deprecated(
            since, message=message, name=name, alternative=alternative,
            obj_type=type_name,
            warning_type=PhotutilsDeprecationWarning)(obj)

        message = message.format(func=name, obj_type=type_name,
                                 alternative=alternative)
        replace_docstring_message(result, message, doc_message)
        return result

    return decorator


def replace_docstring_message(obj, message, doc_message):
    """
    Replace ``message`` with ``doc_message`` in the docstrings that
    `astropy.utils.decorators.deprecated` changed.

    Parameters
    ----------
    obj : object
        The object returned by `astropy.utils.decorators.deprecated`.
        For a class, the docstrings of its ``__init__`` and ``__new__``
        methods are also changed.

    message : str
        The warning message.

    doc_message : str
        The message for the docstring note.
    """
    targets = [obj, getattr(obj, '__func__', None)]
    if isinstance(obj, type):
        targets.extend(obj.__dict__.get(name)
                       for name in ('__init__', '__new__'))
    for target in targets:
        if target is None:
            continue
        doc = target.__doc__
        if doc and message in doc:
            target.__doc__ = doc.replace(message, doc_message, 1)


def deprecated_renamed_argument(old_name, new_name, since, *, until=None,
                                alternative=None):
    """
    Decorator to warn when a renamed argument is used.

    This is a wrapper around
    `astropy.utils.decorators.deprecated_renamed_argument` that allows
    for an optional ``until`` parameter to specify when the old argument
    name will be removed. If ``until`` is provided, the warning message
    will include both the deprecation version and the removal version.

    Several arguments can be deprecated by a single decorator by
    passing lists for ``old_name`` and ``new_name``. The warnings are
    then issued by a single wrapper. When that wrapper is the outermost
    one, its warnings point at the caller of the decorated function.

    Parameters
    ----------
    old_name : str or list of str
        The old (deprecated) argument name or names.

    new_name : str, `None`, or list of str or `None`
        The new argument name that should be used instead, or `None` if
        the argument has been removed entirely. If ``old_name`` is a
        list, this must be a list of the same length.

    since : str, int, or list of str or int
        The version in which the argument was renamed or removed. If
        ``old_name`` is a list, this can be a single version for all
        of the names or a list of the same length.

    until : str or int, optional
        The version in which the old argument name will be removed. If
        `None`, the removal version is not mentioned in the warning
        message.

    alternative : str, `None`, or list of str or `None`, optional
        The argument to use instead of a removed argument, which is
        one whose ``new_name`` is `None`. The warning message names
        it. If ``old_name`` is a list, this must be `None` or a list of
        the same length.

    Returns
    -------
    decorator : function
        A decorator function that can be applied to any function to warn
        about the use of a renamed argument.

    Raises
    ------
    ValueError
        If ``alternative`` is given for an argument that has a new
        name.
    """
    if isinstance(old_name, (list, tuple)):
        old_names = list(old_name)
        new_names = list(new_name)
        if isinstance(since, (list, tuple)):
            since_list = list(since)
        else:
            since_list = [since] * len(old_names)
        if until is None and alternative is None:
            return astropy_deprecated_renamed_argument(
                old_names, new_names, since_list,
                warning_type=PhotutilsDeprecationWarning)
        if alternative is None:
            alternative = [None] * len(old_names)
        messages = [renamed_argument_message(old, new, version, until,
                                             alternative=alt)
                    for old, new, version, alt
                    in zip(old_names, new_names, since_list, alternative,
                           strict=True)]
        return astropy_deprecated_renamed_argument(
            old_names, new_names, since_list, message=messages,
            warning_type=PhotutilsDeprecationWarning)

    if until is None and alternative is None:
        return astropy_deprecated_renamed_argument(
            old_name, new_name, since,
            warning_type=PhotutilsDeprecationWarning)

    message = renamed_argument_message(old_name, new_name, since, until,
                                       alternative=alternative)
    return astropy_deprecated_renamed_argument(
        old_name, new_name, since, message=message,
        warning_type=PhotutilsDeprecationWarning)


def renamed_argument_message(old_name, new_name, since, until, *,
                             alternative=None):
    """
    Return the warning message for a renamed or removed argument.

    Parameters
    ----------
    old_name : str
        The old (deprecated) argument name.

    new_name : str or `None`
        The new argument name, or `None` if the argument was removed.

    since : str or int
        The version in which the argument was renamed or removed.

    until : str, int, or `None`
        The version in which the old argument name will be removed. If
        `None`, the removal version is not mentioned in the message.

    alternative : str or `None`, optional
        The argument to use instead of a removed argument.

    Returns
    -------
    message : str
        The warning message.

    Raises
    ------
    ValueError
        If ``alternative`` is given for an argument that has a new
        name.
    """
    if new_name is not None and alternative is not None:
        msg = (f'An alternative cannot be given for {old_name!r}, '
               f'which was renamed to {new_name!r}')
        raise ValueError(msg)

    if until is None:
        remove_version = 'a future version'
    else:
        remove_version = 'version ' + str(until)
    message = (f"'{old_name}' was deprecated in version {since} and will "
               f'be removed in {remove_version}.')
    if new_name is None:
        new_name = alternative
    if new_name is not None:
        message += f" Use argument '{new_name}' instead."
    return message


def _get_since(since, name):
    """
    Return the deprecation version of a name.

    Parameters
    ----------
    since : str, int, dict, or `None`
        The deprecation version, or a dictionary mapping each
        deprecated name to its deprecation version.

    name : str
        The deprecated name.

    Returns
    -------
    since : str, int, or `None`
        The deprecation version of ``name``, or `None` if ``since``
        is a dictionary that does not contain ``name``.
    """
    if isinstance(since, dict):
        return since.get(name)
    return since


def warn_deprecated_attribute(name, new_name, *, since=None, until=None,
                              stacklevel=2):
    """
    Issue a deprecation warning for a renamed attribute.

    Parameters
    ----------
    name : str
        The deprecated attribute name.

    new_name : str
        The new attribute name.

    since : str or int, optional
        The version in which the attribute was deprecated. If `None`,
        the deprecation version is not mentioned in the warning
        message.

    until : str or int, optional
        The version in which the old attribute name will be removed.
        If `None`, the removal version is not mentioned in the warning
        message.

    stacklevel : int, optional
        The stack level for the warning. A value of 1 points to the
        function that calls this function, and the default of 2 points
        to the caller of that function.
    """
    since_str = ''
    if since is not None:
        since_str = f' in version {since}'
    if until is not None:
        remove_str = 'version ' + str(until)
    else:
        remove_str = 'a future version'
    warn_msg = (f'The {name!r} attribute was deprecated{since_str}. '
                f'Use {new_name!r} instead. It will be removed in '
                f'{remove_str}.')
    warnings.warn(warn_msg, PhotutilsDeprecationWarning,
                  stacklevel=stacklevel + 1)


class DeprecatedDimensionlessArray(np.ndarray):
    # numpydoc ignore: PR02
    """
    A plain array that still answers the attributes of a dimensionless
    `~astropy.units.Quantity`, with a deprecation warning.

    This is the transitional return type of a property that changes
    from a dimensionless `~astropy.units.Quantity` to a plain
    `~numpy.ndarray`. The array behaves as a plain array, and it is not
    a `~astropy.units.Quantity`. The ``value`` and ``unit`` attributes
    and the ``to`` and ``to_value`` methods still work, and each emits
    a `~photutils.utils.exceptions.PhotutilsDeprecationWarning`.
    Slices, copies, single elements, and the float results of
    arithmetic and rounding keep these attributes. The result of a
    NumPy ufunc that is not a float (e.g., a comparison) is a plain
    `~numpy.ndarray`.

    Astropy looks up the ``unit``, ``value``, ``to``, and ``to_value``
    attributes of the arrays that it is given (e.g., when an array
    is multiplied by or concatenated with a
    `~astropy.units.Quantity`). Those lookups raise an `AttributeError`
    without a warning, so astropy treats the array as a plain array.
    The NumPy functions defer to the other array types that override
    them, so a `~astropy.units.Quantity` input keeps its unit.

    Only astropy is treated this way. Any other code that looks up
    these attributes (e.g., to test whether an array has a unit) finds
    a dimensionless unit, as it did for the
    `~astropy.units.Quantity`, and emits the warning.

    Parameters
    ----------
    array : array_like
        The dimensionless values.

    name : str
        The name of the property, used in the warning message.

    since : str
        The version in which the Quantity attributes were deprecated.

    until : str
        The version in which the Quantity attributes will be removed.
    """

    def __new__(cls, array, *, name, since, until):
        obj = np.asarray(array).view(cls)
        obj._deprecation = (name, since, until)
        return obj

    def __array_finalize__(self, obj):
        self._deprecation = getattr(obj, '_deprecation', None)

    def __array_wrap__(self, array, context=None, return_scalar=False):
        if array.dtype.kind != 'f':
            # Only a float result keeps the deprecated attributes. A
            # comparison of a Quantity is a plain boolean array.
            array = array.view(np.ndarray)
            return array[()] if return_scalar else array
        return super().__array_wrap__(array, context, return_scalar)

    def __array_function__(self, func, types, args, kwargs):
        # Defer to the other array types that override the NumPy
        # functions (e.g., Quantity). The default implementation calls
        # the function for every ndarray subclass, which drops the unit
        # of a Quantity.
        default = np.ndarray.__array_function__
        for type_ in types:
            if (not issubclass(type_, DeprecatedDimensionlessArray)
                    and type_.__array_function__ is not default):
                return NotImplemented
        return super().__array_function__(func, types, args, kwargs)

    def __getitem__(self, item):
        result = super().__getitem__(item)
        if not isinstance(result, np.ndarray):
            # A single element keeps the deprecated attributes, as the
            # element of a Quantity does
            result = np.asarray(result).view(type(self))
            result._deprecation = self._deprecation
        return result

    def __hash__(self):
        # A single element is hashable, as the element of a Quantity
        # and a NumPy scalar are
        if self.ndim != 0:
            msg = f'unhashable type: {type(self).__name__!r}'
            raise TypeError(msg)
        value = self.item()
        if self.dtype.kind in 'fc' and np.isnan(value):
            # A NaN is hashed by the identity of its object, and the
            # value here is a temporary object
            return object.__hash__(self)
        return hash(value)

    def __round__(self, ndigits=None):
        # A single element can be rounded, as the element of a
        # Quantity and a NumPy scalar can
        if self.ndim != 0:
            msg = (f"type {type(self).__name__} doesn't define "
                   '__round__ method')
            raise TypeError(msg)
        if ndigits is None:
            return round(self.item())
        return self.round(ndigits)

    def round(self, decimals=0, out=None):
        """
        Return the array with each element rounded to the given number
        of decimals.

        Parameters
        ----------
        decimals : int, optional
            The number of decimals.

        out : `~numpy.ndarray`, optional
            The array in which to place the result.

        Returns
        -------
        result : `~numpy.ndarray`
            The rounded array, which keeps the deprecated attributes
            unless ``out`` is input.
        """
        result = super().round(decimals, out)
        if out is None and not isinstance(result, type(self)):
            # NumPy returns a plain array for a nonzero number of
            # decimals
            result = np.asarray(result).view(type(self))
            result._deprecation = self._deprecation
        return result

    @staticmethod
    def _hide_from_astropy(attr):
        """
        Raise an `AttributeError` if the attribute of the array is
        looked up by astropy.

        Parameters
        ----------
        attr : str
            The name of the attribute.
        """
        # Frame 0 is this function and frame 1 is the property
        module = sys._getframe(2).f_globals.get('__name__', '')
        if module == 'astropy' or module.startswith('astropy.'):
            raise AttributeError(attr)

    def _warn(self, attr):
        """
        Emit the deprecation warning for a Quantity attribute.

        Parameters
        ----------
        attr : str
            The name of the attribute.
        """
        if self._deprecation is None:
            # The property name is not kept by an unpickled array
            prefix = 'This property is a plain array'
            suffix = 'is deprecated'
        else:
            name, since, until = self._deprecation
            prefix = f'The {name!r} property is a plain array'
            suffix = (f'was deprecated in version {since} and will be '
                      f'removed in version {until}')
        msg = (f'{prefix}, not a dimensionless Quantity. The {attr!r} '
               f'attribute of the array {suffix}. Use the array directly.')
        # The stack level points to the caller of the property or method
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=3)

    @property
    def value(self):
        """
        The values as a plain array (deprecated).
        """
        self._hide_from_astropy('value')
        self._warn('value')
        return self.view(np.ndarray)[()]

    @property
    def unit(self):
        """
        The dimensionless unit (deprecated).
        """
        self._hide_from_astropy('unit')
        self._warn('unit')
        return u.dimensionless_unscaled

    @property
    def to_value(self):
        """
        The method that returns the values in a dimensionless unit
        (deprecated).
        """
        self._hide_from_astropy('to_value')
        return self._to_value

    @property
    def to(self):
        """
        The method that returns a Quantity in a dimensionless unit
        (deprecated).
        """
        self._hide_from_astropy('to')
        return self._to

    def _to_value(self, *args, **kwargs):
        """
        Return the values in the given dimensionless unit.

        Parameters
        ----------
        *args : tuple
            The positional arguments of the ``to_value`` method of
            `~astropy.units.Quantity`.

        **kwargs : dict, optional
            The keyword arguments of the ``to_value`` method of
            `~astropy.units.Quantity`.

        Returns
        -------
        result : `~numpy.ndarray`
            The values.
        """
        self._warn('to_value')
        quantity = u.Quantity(self.view(np.ndarray), copy=False)
        return quantity.to_value(*args, **kwargs)

    def _to(self, *args, **kwargs):
        """
        Return a Quantity in the given dimensionless unit.

        Parameters
        ----------
        *args : tuple
            The positional arguments of the ``to`` method of
            `~astropy.units.Quantity`.

        **kwargs : dict, optional
            The keyword arguments of the ``to`` method of
            `~astropy.units.Quantity`.

        Returns
        -------
        result : `~astropy.units.Quantity`
            The quantity.
        """
        self._warn('to')
        quantity = u.Quantity(self.view(np.ndarray), copy=False)
        return quantity.to(*args, **kwargs)


def deprecated_attribute(name, new_name, since, *, until=None):
    """
    Make a property for a renamed attribute.

    Getting or setting the returned property issues a deprecation
    warning and forwards to the ``new_name`` attribute. Use it, instead
    of `deprecated_getattr`, for an attribute that users can set,
    because an assignment to the old name would otherwise create a new
    attribute that nothing reads.

    Parameters
    ----------
    name : str
        The deprecated attribute name.

    new_name : str
        The new attribute name.

    since : str or int
        The version in which the attribute was deprecated.

    until : str or int, optional
        The version in which the old attribute name will be removed.
        If `None`, the removal version is not mentioned in the warning
        message.

    Returns
    -------
    result : property
        The property to assign to the old name in the class body.
    """
    def getter(self):  # numpydoc ignore=GL08
        warn_deprecated_attribute(name, new_name, since=since,
                                  until=until, stacklevel=2)
        return getattr(self, new_name)

    def setter(self, value):  # numpydoc ignore=GL08
        warn_deprecated_attribute(name, new_name, since=since,
                                  until=until, stacklevel=2)
        setattr(self, new_name, value)

    doc = f"""
    Deprecated alias of ``{new_name}``.

    .. deprecated:: {since}
        Use ``{new_name}`` instead.
    """
    return property(getter, setter, doc=doc)


def deprecated_getattr(instance, name, deprecated_map, *, since=None,
                       until=None):
    """
    Handle deprecated attribute access on an instance.

    This is a helper function for ``__getattr__`` methods on classes
    that have deprecated attribute names. It checks if ``name`` is in
    ``deprecated_map`` and, if so, issues a deprecation warning and
    returns the value of the new attribute. Otherwise, it raises an
    `AttributeError`.

    Parameters
    ----------
    instance : object
        The instance on which the attribute was accessed.

    name : str
        The attribute name that was accessed.

    deprecated_map : dict
        A dictionary mapping old (deprecated) attribute names to their
        new attribute names.

    since : str, int, or dict, optional
        The version in which the attribute was deprecated, or a
        dictionary mapping each deprecated attribute name to its
        version. If `None`, the deprecation version is not mentioned
        in the warning message.

    until : str or int, optional
        The version in which the old attribute name will be removed.
        If `None`, the removal version is not mentioned in the warning
        message.

    Returns
    -------
    value : object
        The value of the new attribute.

    Raises
    ------
    AttributeError
        If ``name`` is not in ``deprecated_map``.
    """
    if name in deprecated_map:
        new_name = deprecated_map[name]
        warn_deprecated_attribute(name, new_name,
                                  since=_get_since(since, name),
                                  until=until, stacklevel=3)
        return getattr(instance, new_name)

    msg = f'{type(instance).__name__!r} object has no attribute {name!r}'
    raise AttributeError(msg)


def deprecated_positional_kwargs(since, *, until=None, stacklevel=2):
    """
    Decorator to warn when optional arguments are passed positionally.

    Parameters that have no default value (i.e., required parameters)
    are allowed positionally. Parameters with default values (i.e.,
    optional parameters) will trigger a deprecation warning if passed
    positionally.

    Parameters
    ----------
    since : str or int
        The version in which passing optional arguments positionally is
        deprecated.

    until : str or int, optional
        The version in which passing optional arguments positionally
        will be removed. If `None`, the removal version is not mentioned
        in the warning message.

    stacklevel : int, optional
        The stack level for the warning. The default of 2 points to
        the caller of the decorated function. Use 3 when the decorated
        function is wrapped by one other decorator, placed outside this
        one, so that the warning still points to the caller.

    Returns
    -------
    decorator : function
        A decorator function that can be applied to any function to warn
        about positional arguments.
    """
    def decorator(func):  # numpydoc ignore=GL08
        since_str = str(since)
        until_str = str(until) if until is not None else None
        sig = inspect.signature(func)
        n_positional = 0
        param_names = []
        for name, param in sig.parameters.items():
            if param.kind not in (inspect.Parameter.POSITIONAL_ONLY,
                                  inspect.Parameter.POSITIONAL_OR_KEYWORD):
                continue
            param_names.append(name)
            if param.default is inspect.Parameter.empty:
                n_positional += 1

        @wraps(func)
        def wrapper(*args, **kwargs):  # numpydoc ignore=GL08
            # Only the optional parameters that can be passed
            # positionally are named. Positional arguments beyond them
            # are left to the function call.
            extra_names = param_names[n_positional:len(args)]
            if extra_names:
                quoted = [f"'{name}'" for name in extra_names]
                if len(quoted) == 1:
                    params_str = quoted[0]
                    pronoun = 'it'
                    kwarg_noun = 'a keyword argument'
                elif len(quoted) == 2:
                    params_str = f'{quoted[0]} and {quoted[1]}'
                    pronoun = 'them'
                    kwarg_noun = 'keyword arguments'
                else:
                    params_str = (', '.join(quoted[:-1])
                                  + f', and {quoted[-1]}')
                    pronoun = 'them'
                    kwarg_noun = 'keyword arguments'
                examples_str = ', '.join(f'{name}=...' for name in extra_names)
                remove_str = 'a future version'
                if until_str is not None:
                    remove_str = f'version {until_str}'
                msg = (f'Passing {params_str} positionally to '
                       f"'{func.__name__}' is deprecated as of version "
                       f'{since_str} and will be removed in {remove_str}. '
                       f'Pass {pronoun} as {kwarg_noun} instead '
                       f'(e.g., {examples_str}).')
                warnings.warn(msg, PhotutilsDeprecationWarning,
                              stacklevel=stacklevel)
            return func(*args, **kwargs)
        return wrapper
    return decorator


class DeprecatedColumnMixin:
    """
    A mixin to handle deprecated column names in Astropy tables.

    This mixin overrides common table methods to intercept calls
    using old column names. It translates them to new names, issues a
    deprecation warning, and then calls the original parent method via
    ``super()``. This works because instances are created directly
    from a concrete subclass (``DeprecatedColumnTable`` or
    ``DeprecatedColumnQTable``) in which this mixin precedes the Astropy
    table class in the method resolution order.
    """

    deprecation_map = None
    _deprecation_since = None
    _deprecation_until = None

    def _warn_deprecated(self, name, new_name, *, stacklevel=5):
        """
        Issue a deprecation warning for a column name.

        Parameters
        ----------
        name : str
            The deprecated column name.

        new_name : str
            The new column name.

        stacklevel : int, optional
            The stack level for the warning. The default of 5 points
            to the caller of a public table method that calls
            ``_translate_names``, which calls ``_translate_name``,
            which calls this method.
        """
        since = _get_since(self._deprecation_since, name)
        since_str = ''
        if since is not None:
            since_str = f' in version {since}'
        if self._deprecation_until is not None:
            remove_str = 'version ' + str(self._deprecation_until)
        else:
            remove_str = 'a future version'
        msg = (f"The column name '{name}' was deprecated{since_str}. Use "
               f"'{new_name}' instead. It will be removed in "
               f'{remove_str}. Once you have updated your code to use '
               f"'{new_name}', you may use the context manager "
               '``use_future_column_names()`` (recommended) to opt into a '
               'standard QTable without the deprecated column name mapping.')
        warnings.warn(msg, PhotutilsDeprecationWarning,
                      stacklevel=stacklevel)

    def _translate_name(self, name, *, stacklevel=5):
        """
        Translate a single name, issue a warning, and return the new
        name.

        Parameters
        ----------
        name : str
            The column name to be translated.

        stacklevel : int, optional
            The stack level for the warning. The default of 5 points
            to the caller of the public table method.

        Returns
        -------
        result : str
            The translated new column name, or the original name if it
            is not deprecated.
        """
        if self.deprecation_map and name in self.deprecation_map:
            new_name = self.deprecation_map[name]
            self._warn_deprecated(name, new_name, stacklevel=stacklevel)
            return new_name
        return name

    def _translate_names(self, names, *, stacklevel=5):
        """
        Translate a single name or a list/tuple of names.

        Parameters
        ----------
        names : str or list or tuple
            The column name(s) to be translated.

        stacklevel : int, optional
            The stack level for the warning. The default of 5 points
            to the caller of the public table method.

        Returns
        -------
        result : str or list
            The translated new column name(s). A list is returned for
            both list and tuple input. Any other nonstring input is
            returned unchanged.
        """
        if isinstance(names, (list, tuple)):
            return [self._translate_name(name, stacklevel=stacklevel)
                    for name in names]

        if not isinstance(names, str):
            return names

        return self._translate_name(names, stacklevel=stacklevel)

    def __contains__(self, name):
        """
        Override for ``in`` checks.
        """
        if (isinstance(name, str) and self.deprecation_map
                and name in self.deprecation_map):
            new_name = self.deprecation_map[name]
            self._warn_deprecated(name, new_name, stacklevel=3)
            return new_name in self.colnames
        return name in self.colnames

    def __getitem__(self, item):
        """
        Override for item access.
        """
        if isinstance(item, (str, list, tuple)):
            item = self._translate_names(item)
        result = super().__getitem__(item)
        if isinstance(result, type(self)) and self.deprecation_map:
            result.deprecation_map = self.deprecation_map
            result._deprecation_since = self._deprecation_since
            result._deprecation_until = self._deprecation_until
        return result

    def __setitem__(self, item, value):
        """
        Override for item assignment.
        """
        if isinstance(item, str):
            item = self._translate_names(item)
        super().__setitem__(item, value)

    def __delitem__(self, item):
        """
        Override for item deletion.
        """
        if isinstance(item, str):
            item = self._translate_names(item)
        super().__delitem__(item)

    def keep_columns(self, names):
        """
        Override for keeping specified columns.

        Parameters
        ----------
        names : str or list or tuple
            The name(s) of the column(s) to keep.
        """
        names = self._translate_names(names)
        super().keep_columns(names)

    def remove_column(self, name):
        """
        Override for column removal.

        Parameters
        ----------
        name : str
            The name of the column to be removed.
        """
        name = self._translate_names(name)
        super().remove_column(name)

    def remove_columns(self, names):
        """
        Override for multiple column removal.

        Parameters
        ----------
        names : str or list or tuple
            The name(s) of the column(s) to be removed.
        """
        names = self._translate_names(names)
        super().remove_columns(names)

    def rename_column(self, name, new_name):
        """
        Override for column renaming.

        Parameters
        ----------
        name : str
            The current name of the column to be renamed.

        new_name : str
            The new name for the column.
        """
        name = self._translate_names(name)
        super().rename_column(name, new_name)

    def rename_columns(self, names, new_names):
        """
        Override for multiple column renaming.

        Parameters
        ----------
        names : list or tuple
            A list or tuple of current column names to be renamed.

        new_names : list or tuple
            A list or tuple of new names for the columns.
        """
        names = self._translate_names(names)
        super().rename_columns(names, new_names)

    def replace_column(self, name, col, **kwargs):
        """
        Override for column replacement.

        Parameters
        ----------
        name : str
            The current name of the column to be replaced.

        col : `Column` or `MaskedColumn`
            The new column to replace the existing one.

        **kwargs : dict, optional
            Additional keyword arguments passed to the parent method.
        """
        name = self._translate_names(name)
        super().replace_column(name, col, **kwargs)

    def add_index(self, names):
        """
        Override for index addition.

        Parameters
        ----------
        names : str or list or tuple
            The name(s) of the column(s) to be indexed.
        """
        names = self._translate_names(names)
        super().add_index(names)

    def remove_indices(self, names):
        """
        Override for index removal.

        Parameters
        ----------
        names : str
            The name of the column whose indices are to be removed.
        """
        names = self._translate_names(names)
        super().remove_indices(names)

    def sort(self, keys, **kwargs):
        """
        Override for sorting.

        Parameters
        ----------
        keys : str or list or tuple
            The name(s) of the column(s) to sort by.

        **kwargs : dict, optional
            Additional keyword arguments (e.g., ``kind``, ``reverse``)
            passed to the parent method.
        """
        keys = self._translate_names(keys)
        super().sort(keys, **kwargs)

    def group_by(self, keys, **kwargs):
        """
        Override for grouping.

        Parameters
        ----------
        keys : str or list or tuple
            The name(s) of the column(s) to group by.

        **kwargs : dict, optional
            Additional keyword arguments passed to the parent method.
        """
        keys = self._translate_names(keys)
        return super().group_by(keys, **kwargs)

    def copy(self, *, copy_data=True):
        """
        Override to preserve the deprecation map on copy.

        Parameters
        ----------
        copy_data : bool, optional
            Whether to copy the data. The default is `True`.

        Returns
        -------
        result : `DeprecatedColumnTable` or `DeprecatedColumnQTable`
            A copy of the table with the deprecation map preserved.
        """
        new_table = super().copy(copy_data=copy_data)
        new_table.deprecation_map = (self.deprecation_map.copy()
                                     if self.deprecation_map
                                     else None)
        new_table._deprecation_since = self._deprecation_since
        new_table._deprecation_until = self._deprecation_until
        return new_table

    def __deepcopy__(self, memo):
        out = self.copy(copy_data=False)
        for name in out.colnames:
            out.columns.__setitem__(name, deepcopy(self[name]), validated=True)
        out.meta = deepcopy(self.meta)
        return out


class DeprecatedColumnTable(DeprecatedColumnMixin, Table):
    """
    An Astropy Table with built-in support for deprecated names.
    """


class DeprecatedColumnQTable(DeprecatedColumnMixin, QTable):
    """
    An Astropy QTable with built-in support for deprecated names.
    """


def create_empty_deprecated_qtable(deprecation_map, *, since=None,
                                   until=None, **kwargs):
    """
    Create an empty `DeprecatedColumnQTable`.

    This is useful when building a table column by column rather than
    from a complete data dictionary.

    If future column names are enabled (via
    ``photutils.future_column_names`` or the
    `~photutils.use_future_column_names` context manager), a standard
    `~astropy.table.QTable` is returned instead, with no deprecation
    behavior.

    Parameters
    ----------
    deprecation_map : dict
        A dictionary mapping old (deprecated) names to new names.

    since : str, int, or dict, optional
        The version in which the column names were deprecated, or a
        dictionary mapping each deprecated column name to its
        version. If `None`, the deprecation version is not mentioned
        in the warning message.

    until : str or int, optional
        The version in which the old column names will be removed. If
        `None`, the removal version is not mentioned in the warning
        message.

    **kwargs : dict, optional
        Any other keywords accepted by the `~astropy.table.QTable`
        constructor (e.g., ``meta={...}``).

    Returns
    -------
    table : `DeprecatedColumnQTable` or `~astropy.table.QTable`
        A new empty QTable instance. If future column names are
        enabled, a standard `~astropy.table.QTable` is returned.

    Examples
    --------
    Create an empty table and add columns incrementally:

    >>> import warnings
    >>> from photutils.utils._deprecation import (
    ...     create_empty_deprecated_qtable)
    >>> dep_map = {'xcentroid': 'x_centroid'}
    >>> table = create_empty_deprecated_qtable(dep_map)
    >>> table['x_centroid'] = [1.0, 2.0, 3.0]
    >>> table.colnames
    ['x_centroid']

    Accessing via the deprecated name issues a warning:

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter('ignore')
    ...     col = table['xcentroid']
    >>> float(col[0])
    1.0
    """
    if get_future_column_names():
        return QTable(**kwargs)

    table = DeprecatedColumnQTable(**kwargs)
    table.deprecation_map = deprecation_map
    table._deprecation_since = since
    table._deprecation_until = until
    return table


def create_deprecated_table_from_data(data, deprecation_map, *,
                                      since=None, until=None,
                                      use_qtable=False, **kwargs):
    """
    Create a new table from scratch with deprecated column name support.

    This function takes raw data and a deprecation map, renames the
    data keys internally, and constructs the appropriate ``Table`` or
    ``QTable`` subclass. All other keywords are passed directly to the
    underlying table constructor.

    If future column names are enabled (via
    ``photutils.future_column_names`` or the
    `~photutils.use_future_column_names` context manager), a standard
    `~astropy.table.QTable` or `~astropy.table.Table` is returned
    instead, with no deprecation behavior.

    Parameters
    ----------
    data : dict
        A dictionary of data for the table, using the OLD (soon to be
        deprecated) column names as keys.

    deprecation_map : dict
        A dictionary mapping old (deprecated) names to new names.

    since : str, int, or dict, optional
        The version in which the column names were deprecated, or a
        dictionary mapping each deprecated column name to its
        version. If `None`, the deprecation version is not mentioned
        in the warning message.

    until : str or int, optional
        The version in which the old column names will be removed. If
        `None`, the removal version is not mentioned in the warning
        message.

    use_qtable : bool, optional
        If `True`, a `DeprecatedColumnQTable` (or
        `~astropy.table.QTable` when future column names are enabled)
        is created. The default is `False`.

    **kwargs : dict, optional
        Any other keywords accepted by the ``astropy.table.Table``
        constructor (e.g., ``masked=True``, ``meta={...}``).

    Returns
    -------
    table : `DeprecatedColumnTable`, `DeprecatedColumnQTable`, \
            `~astropy.table.Table`, or `~astropy.table.QTable`
        A new table instance with deprecation behavior. If future
        column names are enabled, a standard `~astropy.table.Table` or
        `~astropy.table.QTable` is returned.

    Examples
    --------
    Create a table with deprecated column names:

    >>> import warnings
    >>> from photutils.utils._deprecation import (
    ...     create_deprecated_table_from_data)
    >>> data = {'xcentroid': [1.0, 2.0], 'ycentroid': [3.0, 4.0]}
    >>> dep_map = {'xcentroid': 'x_centroid', 'ycentroid': 'y_centroid'}
    >>> table = create_deprecated_table_from_data(data, dep_map)

    The table stores data under the new column names:

    >>> table.colnames
    ['x_centroid', 'y_centroid']

    Accessing via a deprecated name issues a warning:

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter('ignore')
    ...     col = table['xcentroid']
    >>> float(col[0])
    1.0

    Use ``use_qtable=True`` to create a `~astropy.table.QTable`:

    >>> qtable = create_deprecated_table_from_data(
    ...     data, dep_map, use_qtable=True)
    >>> type(qtable).__name__
    'DeprecatedColumnQTable'
    """
    # Rename the keys in the data dictionary before creation
    renamed_data = {
        deprecation_map.get(k, k): v for k, v in data.items()
    }

    if get_future_column_names():
        table_class = QTable if use_qtable else Table
        return table_class(renamed_data, **kwargs)

    table_class = (DeprecatedColumnQTable if use_qtable
                   else DeprecatedColumnTable)

    # Create the table instance
    table = table_class(renamed_data, **kwargs)
    table.deprecation_map = deprecation_map
    table._deprecation_since = since
    table._deprecation_until = until
    return table
