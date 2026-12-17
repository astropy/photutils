# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for class __repr__ and __str__ strings.
"""

import functools
import inspect
import numbers
import sys

import numpy as np
from astropy.units import Quantity
from astropy.utils.masked import Masked

# The largest 1D array, tuple, list, or dict whose values are shown in
# full. Larger ones, and arrays with more than one dimension, are shown
# by their shape or length.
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


# The value shown for a parameter that is not set, e.g., on a
# partially constructed instance
UNSET = Placeholder('<unset>')


def array_placeholder(shape, *, unit=None, masked=False):
    """
    Make a placeholder that shows the shape of an array.

    Parameters
    ----------
    shape : tuple of int
        The shape of the array.

    unit : `~astropy.units.UnitBase` or `None`, optional
        The unit of the array, if it is a `~astropy.units.Quantity`.

    masked : bool, optional
        Whether the array is a masked array.

    Returns
    -------
    placeholder : `Placeholder`
        The placeholder.
    """
    shape = tuple(int(size) for size in shape)
    text = f'shape={shape}'
    if unit is not None:
        text += f', unit={unit}'
    kind = 'masked array' if masked else 'array'
    return Placeholder(f'<{kind}; {text}>')


def format_number(value, n_digits):
    """
    Format a NumPy or Python bool, integer, float, or complex number.

    Parameters
    ----------
    value : bool, int, float, or complex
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
    if not isinstance(value, numbers.Real):
        # The str of a NumPy complex keeps the precision of its type.
        return str(value)
    if n_digits is None:
        # The str of a NumPy float, unlike its repr, has no type name.
        return str(value)

    text = f'{value:.{n_digits}g}'
    # Keep the decimal point of a whole number (e.g., 256.0), so that
    # it is distinguished from an integer.
    if np.isfinite(float(value)) and not any(char in text for char in '.e'):
        text += '.0'
    return text


def format_array(value, n_digits):
    """
    Format a NumPy array, `~astropy.units.Quantity`, or masked array.

    A masked element is shown as ``--``.

    Parameters
    ----------
    value : `~numpy.ndarray`, `~astropy.units.Quantity`, or masked array
        The value. A masked array can be a `~numpy.ma.MaskedArray`
        (including an `~astropy.table.MaskedColumn`) or an
        `~astropy.utils.masked.Masked` array.

    n_digits : int or `None`
        The number of significant digits for floats.

    Returns
    -------
    text : str
        The formatted value.
    """
    # A Quantity or an astropy Column can have a unit.
    unit = getattr(value, 'unit', None)
    unit = '' if unit is None else unit.to_string()

    masked = isinstance(value, (Masked, np.ma.MaskedArray))
    if value.ndim > 1 or value.size > MAX_LIST_SIZE:
        return repr(array_placeholder(value.shape, unit=unit or None,
                                      masked=masked))

    mask = None
    if isinstance(value, Masked):
        mask = value.mask
        value = value.unmasked
    elif masked:
        mask = np.ma.getmaskarray(value)
        value = np.ma.getdata(value)

    if isinstance(value, Quantity):
        value = value.value

    # A plain array, whose elements are NumPy scalars
    value = np.asarray(value)

    # A list of the elements keeps their NumPy types, unlike tolist().
    items = [value[()]] if value.ndim == 0 else list(value)
    if mask is not None:
        items = [Placeholder('--') if masked else item
                 for item, masked in zip(items, np.ravel(mask), strict=True)]
    text = format_value(items[0] if value.ndim == 0 else items,
                        n_digits=n_digits)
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


def format_mapping(value, n_digits):
    """
    Format a dict.

    Parameters
    ----------
    value : dict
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

    items = [f'{format_value(key, n_digits=n_digits)}: '
             f'{format_value(item, n_digits=n_digits)}'
             for key, item in value.items()]
    return f'{{{", ".join(items)}}}'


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
    if isinstance(value, functools.partial):
        args = [format_object(value.func)]
        args.extend(format_value(arg) for arg in value.args)
        args.extend(f'{key}={format_value(item)}'
                    for key, item in value.keywords.items())
        return f'partial({", ".join(args)})'
    if inspect.isroutine(value) or inspect.isclass(value):
        return value.__name__
    if isinstance(value, np.ufunc):
        return value.__name__
    # The repr of a NumPy random generator or bit generator includes
    # its memory address, and the repr of a SeedSequence spans several
    # lines.
    if (type(value).__repr__ is object.__repr__
            or isinstance(value, (np.random.Generator,
                                  np.random.BitGenerator,
                                  np.random.SeedSequence))):
        return f'<{type(value).__name__}>'
    if isinstance(value, (np.str_, np.bytes_)):
        value = value.item()
    return repr(value)


def format_value(value, *, n_digits=None):
    """
    Format a parameter value for a repr or str.

    NumPy numbers are shown like Python numbers (e.g., ``0.5`` instead
    of ``np.float64(0.5)``). A scalar `~astropy.units.Quantity` is shown
    as its value followed by its unit (e.g., ``30.0 deg``). A 1D array
    with at most 10 elements is shown as a list of its values. Larger
    arrays are shown by their shape (e.g., ``<array; shape=(5, 5)>``).
    A masked element is shown as ``--``. The elements of a tuple, list,
    or dict with at most 10 elements are formatted individually, and a
    longer one is shown by its length (e.g., ``<list; len=20>``). A
    function is shown by its name, and a `functools.partial` by its
    function and arguments (e.g., ``partial(median, axis=0)``). An
    object whose class does not define a repr is shown by its class name
    in angle brackets (e.g., ``<TRFLSQFitter>``) instead of its memory
    address. So are a NumPy random generator, bit generator, and
    `~numpy.random.SeedSequence` (e.g., ``<Generator>``). Other values
    (e.g., strings) use their repr.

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
    if isinstance(value, dict):
        return format_mapping(value, n_digits)
    # A NumPy timedelta is registered as an integer, but it has a unit.
    if (isinstance(value, (bool, np.bool_, numbers.Complex))
            and not isinstance(value, np.timedelta64)):
        return format_number(value, n_digits)
    return format_object(value)


def get_param_value(instance, name):
    """
    Get the value of a parameter attribute of an instance.

    Parameters
    ----------
    instance : object
        The class instance.

    name : str
        The attribute name.

    Returns
    -------
    value : object
        The attribute value, or `UNSET` if the instance has no such
        attribute (e.g., if it is partially constructed).

    Raises
    ------
    AttributeError
        If the attribute exists but raises an `AttributeError` for
        another attribute (e.g., a property with a bug).
    """
    try:
        return getattr(instance, name)
    except AttributeError as exc:
        if exc.name != name or exc.obj is not instance:
            raise
        return UNSET


def format_params(instance, params, overrides, n_digits):
    """
    Get the names and formatted values of the parameters of an
    instance.

    Parameters
    ----------
    instance : object
        The class instance.

    params : str or list of str
        The parameter names. A name that is neither an override nor an
        attribute of ``instance`` gets the ``<unset>`` placeholder (see
        `get_param_value`).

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
            value = get_param_value(instance, param)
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
    qualname = cls.__qualname__
    for i in range(1, len(parts)):
        module_name = '.'.join(parts[:i])
        # Walk the qualified name to support a nested class
        obj = sys.modules.get(module_name)
        for name in qualname.split('.'):
            obj = getattr(obj, name, None)
        if obj is cls:
            return f'{module_name}.{qualname}'
    return f'{cls.__module__}.{qualname}'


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
        The names of the parameters to show, in order. Each name is an
        attribute of ``instance`` or a key of ``overrides``. An
        attribute that is not set (e.g., on a partially constructed
        instance) is shown as ``<unset>``.

    overrides : dict or `None`, optional
        Parameter names and values that replace or add to the
        instance's attributes. This is useful for values that are not
        stored by the instance (e.g., the shape of an input array).
        A value that is a `Placeholder` is shown as its text. The keys
        must also be in ``params``, which sets their order.

    brackets : bool, optional
        Whether to enclose the string in angle brackets. Use angle
        brackets when the parameters are not the arguments of the class
        constructor (e.g., derived quantities or summaries) or when the
        values are rounded with ``n_digits``.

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
        The names of the parameters to show, in order. Each name is an
        attribute of ``instance`` or a key of ``overrides``. An
        attribute that is not set (e.g., on a partially constructed
        instance) is shown as ``<unset>``.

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
