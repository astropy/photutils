# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for class __repr__ and __str__ strings.
"""

import inspect
import numbers
import sys

import numpy as np
from astropy.units import Quantity

# The largest 1D array, tuple, or list whose values are shown in full.
# Larger ones, and arrays with more than one dimension, are shown by
# their shape or length.
MAX_LIST_SIZE = 10


class Placeholder:
    """
    A parameter value that is shown as the given text in a repr or str.

    Parameters
    ----------
    text : str
        The text to show in place of the value.
    """

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text


def array_placeholder(shape, unit=None):
    """
    Make a placeholder that shows the shape of an array.

    Parameters
    ----------
    shape : tuple of int
        The shape of the array.

    unit : `~astropy.units.UnitBase` or `None`, optional
        The unit of the array, if it is a `~astropy.units.Quantity`.

    Returns
    -------
    placeholder : `Placeholder`
        The placeholder.
    """
    shape = tuple(int(size) for size in shape)
    text = f'shape={shape}'
    if unit is not None:
        text += f', unit={unit}'
    return Placeholder(f'<array; {text}>')


def format_number(value, n_digits):
    """
    Format a NumPy or Python bool, integer, or float.

    Parameters
    ----------
    value : bool, int, or float
        The value.

    n_digits : int or `None`
        The number of significant digits for a float. If `None`, the
        shortest text that round-trips the value at its precision is
        used.

    Returns
    -------
    text : str
        The formatted value.
    """
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if n_digits is None:
        # The str of a NumPy float, unlike its repr, has no type name.
        return str(value)

    text = f'{value:.{n_digits}g}'
    # Keep the decimal point of a whole number (e.g., 256.0), so that
    # it is distinguished from an integer.
    if np.isfinite(value) and not any(char in text for char in '.e'):
        text += '.0'
    return text


def format_array(value, n_digits):
    """
    Format a NumPy array or `~astropy.units.Quantity`.

    Parameters
    ----------
    value : `~numpy.ndarray` or `~astropy.units.Quantity`
        The value.

    n_digits : int or `None`
        The number of significant digits for floats.

    Returns
    -------
    text : str
        The formatted value.
    """
    unit = ''
    if isinstance(value, Quantity):
        unit = value.unit.to_string()
        value = np.asarray(value.value)

    if value.ndim > 1 or value.size > MAX_LIST_SIZE:
        return repr(array_placeholder(value.shape, unit=unit or None))

    # A list of the elements keeps their NumPy types, unlike tolist().
    items = value[()] if value.ndim == 0 else list(value)
    text = format_value(items, n_digits=n_digits)
    return f'{text} {unit}' if unit else text


def format_sequence(value, n_digits):
    """
    Format a tuple or list.

    Parameters
    ----------
    value : tuple or list
        The value.

    n_digits : int or `None`
        The number of significant digits for floats.

    Returns
    -------
    text : str
        The formatted value.
    """
    if len(value) > MAX_LIST_SIZE:
        return f'<{type(value).__name__}; len={len(value)}>'

    items = [format_value(item, n_digits=n_digits) for item in value]
    if isinstance(value, list):
        return f'[{", ".join(items)}]'
    if len(items) == 1:
        return f'({items[0]},)'
    return f'({", ".join(items)})'


def format_object(value):
    """
    Format an object that is not a number, array, or sequence.

    Parameters
    ----------
    value : object
        The value.

    Returns
    -------
    text : str
        The formatted value.
    """
    if inspect.isroutine(value):
        return value.__name__
    if type(value).__repr__ is object.__repr__:
        return f'<{type(value).__name__}>'
    return repr(value)


def format_value(value, *, n_digits=None):
    """
    Format a parameter value for a repr or str.

    NumPy numbers are shown like Python numbers (e.g., ``0.5`` instead
    of ``np.float64(0.5)``). A scalar `~astropy.units.Quantity` is shown
    as its value followed by its unit (e.g., ``30.0 deg``). A 1D array
    with at most 10 elements is shown as a list of its values. Larger
    arrays are shown by their shape (e.g., ``<array; shape=(5, 5)>``).
    The elements of a tuple or list with at most 10 elements are
    formatted individually, and a longer tuple or list is shown by its
    length (e.g., ``<list; len=20>``). A function is shown by its name.
    An object whose class does not define a repr is shown by its class
    name in angle brackets (e.g., ``<TRFLSQFitter>``) instead of its
    memory address. Other values (e.g., strings) use their repr.

    Parameters
    ----------
    value : object
        The value.

    n_digits : int or `None`, optional
        The number of significant digits for floats. If `None`, the
        shortest text that round-trips each float at its precision is
        used.

    Returns
    -------
    text : str
        The formatted value.
    """
    if isinstance(value, np.ndarray):
        return format_array(value, n_digits)
    if isinstance(value, (tuple, list)):
        return format_sequence(value, n_digits)

    if isinstance(value, (bool, np.bool_, numbers.Real)):
        return format_number(value, n_digits)
    return format_object(value)


def format_params(instance, params, overrides, n_digits):
    """
    Get the names and formatted values of the parameters of an
    instance.

    Parameters
    ----------
    instance : object
        The class instance.

    params : str or list of str
        The parameter names.

    overrides : dict or `None`
        Parameter names and values that replace or add to the
        instance's attributes.

    n_digits : int or `None`
        The number of significant digits for floats.

    Returns
    -------
    result : list of tuple
        The ``(name, text)`` pairs, in the order of ``params``.
    """
    if isinstance(params, str):
        params = [params]
    if overrides is None:
        overrides = {}

    if not set(overrides).issubset(params):
        msg = 'The overrides keys must be a subset of the params list.'
        raise ValueError(msg)

    result = []
    for param in params:
        if param in overrides:
            value = overrides[param]
        else:
            value = getattr(instance, param)
        result.append((param, format_value(value, n_digits=n_digits)))
    return result


def get_public_path(cls):
    """
    Get the import path of a class from its shortest public module.

    For example, the path of the ``DAOStarFinder`` class, which is
    defined in ``photutils.detection.daofinder``, is
    ``photutils.detection.DAOStarFinder``. A class that no parent
    module exports (e.g., a private class) uses its own module path.

    Parameters
    ----------
    cls : type
        The class.

    Returns
    -------
    path : str
        The import path of the class.
    """
    parts = cls.__module__.split('.')
    for i in range(1, len(parts)):
        module = sys.modules.get('.'.join(parts[:i]))
        if getattr(module, cls.__name__, None) is cls:
            return f'{module.__name__}.{cls.__name__}'
    return f'{cls.__module__}.{cls.__name__}'


def make_repr(instance, params, *, overrides=None, brackets=False,
              n_digits=None):
    """
    Make the one-line ``__repr__`` string of a class instance.

    The string has the form ``ClassName(name=value, ...)``. The values
    are formatted with `format_value`.

    Parameters
    ----------
    instance : object
        The class instance.

    params : str or list of str
        The names of the parameters to show, in order. Each name must
        be an attribute of ``instance`` or a key of ``overrides``.

    overrides : dict or `None`, optional
        Parameter names and values that replace or add to the
        instance's attributes. This is useful for values that are not
        stored by the instance (e.g., the shape of an input array).
        A value that is a `Placeholder` is shown as its text. The keys
        must also be in ``params``, which sets their order.

    brackets : bool, optional
        Whether to enclose the string in angle brackets. Use angle
        brackets when the parameters are not the arguments of the class
        constructor (e.g., derived quantities or summaries).

    n_digits : int or `None`, optional
        The number of significant digits for floats. If `None`, the
        shortest text that round-trips each float is used.

    Returns
    -------
    repr_str : str
        The repr string.
    """
    params = format_params(instance, params, overrides, n_digits)
    text = ', '.join(f'{name}={value}' for name, value in params)
    repr_str = f'{instance.__class__.__name__}({text})'
    if brackets:
        repr_str = f'<{repr_str}>'
    return repr_str


def make_str(instance, params, *, overrides=None, n_digits=None):
    """
    Make the multiline ``__str__`` string of a class instance.

    The string has the public import path of the class (see
    `get_public_path`) in angle brackets, followed by one ``name:
    value`` line per parameter. The values are
    formatted with `format_value`.

    Parameters
    ----------
    instance : object
        The class instance.

    params : str or list of str
        The names of the parameters to show, in order. Each name must
        be an attribute of ``instance`` or a key of ``overrides``.

    overrides : dict or `None`, optional
        Parameter names and values that replace or add to the
        instance's attributes. A value that is a `Placeholder` is shown
        as its text. The keys must also be in ``params``, which sets
        their order.

    n_digits : int or `None`, optional
        The number of significant digits for floats. If `None`, the
        shortest text that round-trips each float is used.

    Returns
    -------
    str_str : str
        The str string.
    """
    lines = [f'<{get_public_path(instance.__class__)}>']
    params = format_params(instance, params, overrides, n_digits)
    lines.extend(f'{name}: {value}' for name, value in params)
    return '\n'.join(lines)
