# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for validating input parameters, masks, and table column names.
"""

import numbers
import warnings

import astropy.units as u
import numpy as np
from astropy.stats import SigmaClip
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked

from photutils.utils._parameters import (SigmaClipSentinelDefault,
                                         create_default_sigmaclip)
from photutils.utils.exceptions import PhotutilsDeprecationWarning


def validate_int(value, name, *, minimum=1, maximum=None):
    """
    Validate that a value is an integer within the given bounds.

    Only Python and NumPy integers are valid. Bools are rejected even
    though `bool` is a subclass of `int`, and floats are rejected even
    when they have an integral value (e.g., ``2.0``).

    Parameters
    ----------
    value : int
        The value to validate.

    name : str
        The name of the value used in the error messages.

    minimum : int, optional
        The smallest valid value. Use 0 to also accept zero.

    maximum : int or `None`, optional
        The largest valid value. If `None`, the value is not bounded
        above.

    Returns
    -------
    result : int
        The validated value as a Python `int`.

    Raises
    ------
    TypeError
        If ``value`` is not an integer.

    ValueError
        If ``value`` is smaller than ``minimum`` or larger than
        ``maximum``.
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, numbers.Integral)):
        msg = f'{name} must be an integer, got {value!r}'
        raise TypeError(msg)

    # A range message is used when both bounds are set, as in
    # validate_number.
    if maximum is not None:
        if not minimum <= value <= maximum:
            msg = (f'{name} must be an integer in the range '
                   f'[{minimum}, {maximum}], got {value!r}')
            raise ValueError(msg)
    elif value < minimum:
        if minimum == 1:
            msg = f'{name} must be a positive integer, got {value!r}'
        elif minimum == 0:
            msg = f'{name} must be a nonnegative integer, got {value!r}'
        else:
            msg = f'{name} must be an integer >= {minimum}, got {value!r}'
        raise ValueError(msg)

    return int(value)


def validate_number(value, name, *, finite=True, allow_zero=False,
                    maximum=None, allow_maximum=True):
    """
    Validate that a value is a real number within the given bounds.

    The value must be positive, or nonnegative if ``allow_zero`` is
    `True`. Python and NumPy integer and floating-point scalars
    (including 0-d arrays) are valid. Bools, strings, complex numbers,
    non-scalars, and `~astropy.units.Quantity` objects are rejected.
    NaN is always rejected.

    Parameters
    ----------
    value : float
        The value to validate.

    name : str
        The name of the value used in the error messages.

    finite : bool, optional
        Whether the value must be finite. If `False`, positive infinity
        is valid.

    allow_zero : bool, optional
        Whether zero is a valid value.

    maximum : float or `None`, optional
        The largest valid value. If `None`, the value is not bounded
        above. A finite ``maximum`` makes ``finite`` irrelevant.

    allow_maximum : bool, optional
        Whether ``maximum`` itself is a valid value. This keyword is
        ignored if ``maximum`` is `None`.

    Returns
    -------
    result : float
        The validated value as a Python `float`.

    Raises
    ------
    TypeError
        If ``value`` is not a real number.

    ValueError
        If ``value`` is NaN, negative, infinite when ``finite`` is
        `True`, zero when ``allow_zero`` is `False`, larger than
        ``maximum``, or equal to ``maximum`` when ``allow_maximum`` is
        `False`.
    """
    array = np.asarray(value)
    if (isinstance(value, u.Quantity) or array.ndim != 0
            or array.dtype.kind not in 'fiu'
            or np.any(getattr(value, 'mask', False))):
        msg = f'{name} must be a real number, got {value!r}'
        raise TypeError(msg)

    too_small = (np.isnan(array) or array < 0
                 or (array == 0 and not allow_zero))
    if maximum is not None:
        if (too_small or array > maximum
                or (array == maximum and not allow_maximum)):
            lower = '[0' if allow_zero else '(0'
            upper = ']' if allow_maximum else ')'
            msg = (f'{name} must be a number in the range '
                   f'{lower}, {maximum}{upper}, got {value!r}')
            raise ValueError(msg)
        return float(array)

    if too_small or (finite and np.isinf(array)):
        kind = 'nonnegative' if allow_zero else 'positive'
        if finite:
            kind = f'finite {kind}'
        msg = f'{name} must be a {kind} number, got {value!r}'
        raise ValueError(msg)

    return float(array)


def validate_real(value, name):
    """
    Validate that a value is a finite real number of any sign.

    Python and NumPy integer and floating-point scalars (including 0-d
    arrays) are valid. Bools, strings, complex numbers, non-scalars,
    masked values, and `~astropy.units.Quantity` objects are rejected.

    Parameters
    ----------
    value : float
        The value to validate.

    name : str
        The name of the value used in the error messages.

    Returns
    -------
    result : float
        The validated value as a Python `float`.

    Raises
    ------
    TypeError
        If ``value`` is not a real number.

    ValueError
        If ``value`` is not finite.
    """
    array = np.asarray(value)
    if (isinstance(value, u.Quantity) or array.ndim != 0
            or array.dtype.kind not in 'fiu'
            or np.any(getattr(value, 'mask', False))):
        msg = f'{name} must be a real number, got {value!r}'
        raise TypeError(msg)
    if not np.isfinite(array):
        msg = f'{name} must be a finite number, got {value!r}'
        raise ValueError(msg)
    return float(array)


def validate_origin(origin, *, name='origin'):
    """
    Validate an ``(x, y)`` origin.

    Parameters
    ----------
    origin : array_like
        The ``(x, y)`` origin. It must contain exactly two finite real
        numbers. Integers and floats are both valid. Bools are rejected,
        even as one element of a sequence.

    name : str, optional
        The name of the value used in the error messages.

    Returns
    -------
    result : (2,) `~numpy.ndarray` of float
        The validated origin.

    Raises
    ------
    TypeError
        If ``origin`` is a `~astropy.units.Quantity` or a
        `~numpy.ma.MaskedArray`, or if it does not contain only real
        numbers.

    ValueError
        If ``origin`` does not contain exactly two values, or if a value
        is not finite.
    """
    type_msg = f'{name} must contain real numbers, got {origin!r}'

    # A Quantity or MaskedArray would otherwise lose its unit or mask in
    # the array conversion below.
    if isinstance(origin, (u.Quantity, np.ma.MaskedArray)):
        raise TypeError(type_msg)

    # A bool element of a sequence with a number (e.g., (True, 2)) is
    # converted to a numeric array, so it is checked before conversion.
    items = origin if isinstance(origin, (list, tuple)) else ()
    if any(isinstance(item, (bool, np.bool_)) for item in items):
        raise TypeError(type_msg)

    array = np.asarray(origin)
    if array.dtype.kind not in 'fiu':
        raise TypeError(type_msg)

    if array.shape != (2,):
        msg = f'{name} must contain exactly two values, got {origin!r}'
        raise ValueError(msg)

    if not np.all(np.isfinite(array)):
        msg = f'{name} must contain only finite values, got {origin!r}'
        raise ValueError(msg)

    return array.astype(float)


def validate_bool(value, name):
    """
    Validate that a value is a bool.

    Parameters
    ----------
    value : bool
        The value to validate. Both `bool` and `numpy.bool_` are valid.

    name : str
        The name of the value used in the error message.

    Returns
    -------
    result : bool
        The validated value as a Python `bool`.

    Raises
    ------
    TypeError
        If ``value`` is not a bool.
    """
    if not isinstance(value, (bool, np.bool_)):
        msg = f'{name} must be a boolean, got {value!r}'
        raise TypeError(msg)
    return bool(value)


def validate_choice(value, name, choices):
    """
    Validate that a value is one of a set of allowed values.

    Bools and arrays are always rejected, so that, e.g., `True` does
    not match a choice of 1.

    Parameters
    ----------
    value : object
        The value to validate.

    name : str
        The name of the value used in the error message.

    choices : tuple
        The allowed values.

    Returns
    -------
    value : object
        The input ``value``.

    Raises
    ------
    ValueError
        If ``value`` is not one of ``choices``.
    """
    if (not isinstance(value, (bool, np.bool_, np.ndarray))
            and value in choices):
        return value

    options = [repr(choice) for choice in choices]
    if len(options) > 2:
        options = ', '.join(options[:-1]) + f', or {options[-1]}'
    else:
        options = ' or '.join(options)
    msg = f'{name} must be {options}, got {value!r}'
    raise ValueError(msg)


def validate_callable(value, name, *, allow_none=False):
    """
    Validate that a value is callable.

    Parameters
    ----------
    value : callable or `None`
        The value to validate.

    name : str
        The name of the value used in the error message.

    allow_none : bool, optional
        Whether `None` is a valid value.

    Returns
    -------
    value : callable or `None`
        The input ``value``.

    Raises
    ------
    TypeError
        If ``value`` is not callable (or `None` when ``allow_none`` is
        `True`).
    """
    if callable(value) or (allow_none and value is None):
        return value

    kind = 'a callable or None' if allow_none else 'a callable'
    msg = f'{name} must be {kind}, got {value!r}'
    raise TypeError(msg)


def validate_sigma_clip(sigma_clip, *, warn_callable=False, stacklevel=3):
    """
    Validate a ``sigma_clip`` input.

    A `~photutils.utils._parameters.SigmaClipSentinelDefault` sentinel
    is replaced by a new `~astropy.stats.SigmaClip` instance with the
    sentinel's ``sigma`` and ``maxiters`` values. `None` means no sigma
    clipping.

    Parameters
    ----------
    sigma_clip : `~astropy.stats.SigmaClip`, \
            `~photutils.utils._parameters.SigmaClipSentinelDefault`, \
            callable, or `None`
        The input ``sigma_clip`` value.

    warn_callable : bool, optional
        Whether a callable that is not a `~astropy.stats.SigmaClip`
        instance is accepted with a deprecation warning. If `False`, it
        raises a `TypeError`. This is used for the inputs that accepted
        any callable before version 3.2.

    stacklevel : int, optional
        The stack level of the deprecation warning. The default
        attributes the warning to the caller of the function that calls
        this one.

    Returns
    -------
    sigma_clip : `~astropy.stats.SigmaClip`, callable, or `None`
        The validated ``sigma_clip`` value.

    Raises
    ------
    TypeError
        If ``sigma_clip`` is not `None`, a sentinel, a
        `~astropy.stats.SigmaClip` instance, or (when ``warn_callable``
        is `True`) a callable.

    Warns
    -----
    PhotutilsDeprecationWarning
        If ``warn_callable`` is `True` and ``sigma_clip`` is a callable
        that is not a `~astropy.stats.SigmaClip` instance.
    """
    if isinstance(sigma_clip, SigmaClipSentinelDefault):
        return create_default_sigmaclip(sigma=sigma_clip.sigma,
                                        maxiters=sigma_clip.maxiters)

    if sigma_clip is None or isinstance(sigma_clip, SigmaClip):
        return sigma_clip

    msg = ('sigma_clip must be an astropy SigmaClip instance or None, '
           f'got {sigma_clip!r}')

    # Remove in 4.0, along with the warn_callable and stacklevel
    # keywords
    if warn_callable and callable(sigma_clip):
        msg = (f'{msg}. A callable that is not a SigmaClip instance is '
               'deprecated and will raise a TypeError in version 4.0.')
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=stacklevel)
        return sigma_clip

    raise TypeError(msg)


def as_pair(name, value, *, minimum=None, upper_bound=None,
            check_odd=False):
    """
    Define a pair of integer values as a 1D array.

    Only Python and NumPy integers are valid. Bools are rejected, even
    as one element of a sequence, and floats are rejected even when
    they have an integral value (e.g., ``2.0``).

    Parameters
    ----------
    name : str
        The name of the parameter, which is used in error messages.

    value : int or int array_like
        The input value. A scalar is used for both elements of the
        pair.

    minimum : int or `None`, optional
        The smallest allowed value for both elements. If `None`, the
        values are not bounded below.

    upper_bound : tuple of 2 int, optional
        A tuple defining the allowed upper bounds of the value along
        each axis. For each axis, if ``value`` is larger than the bound,
        it is reset to the bound. ``upper_bound`` is typically set to
        an image shape. If ``check_odd`` is `True`, a warning is issued
        when the value is reset. If the bound is even, the value is also
        reduced to the next lower odd value.

    check_odd : bool, optional
        Whether to raise a `ValueError` if the values are not odd along
        both axes.

    Returns
    -------
    result : (2,) `~numpy.ndarray` of int64
        The pair as a 1D array of two integers.

    Raises
    ------
    TypeError
        If ``value`` does not contain only integers.

    ValueError
        If ``value`` does not have one or two elements, if a value is
        smaller than ``minimum``, or if ``check_odd`` is `True` and a
        value is even, including after the value is reset to
        ``upper_bound``.

    Examples
    --------
    >>> from photutils.utils._validation import as_pair

    >>> print(as_pair('myparam', 4))
    [4 4]

    >>> print(as_pair('myparam', (3, 4)))
    [3 4]

    >>> print(as_pair('myparam', 0, minimum=0))
    [0 0]
    """
    type_msg = (f'{name} must be an integer or a pair of integers, '
                f'got {value!r}')

    # A Quantity or MaskedArray would otherwise keep its unit or mask
    # through the array conversion below.
    if isinstance(value, (u.Quantity, np.ma.MaskedArray)):
        raise TypeError(type_msg)

    array = np.atleast_1d(value)
    if array.ndim != 1:
        msg = f'{name} must be 1D'
        raise ValueError(msg)
    if len(array) not in (1, 2):
        msg = f'{name} must have 1 or 2 elements'
        raise ValueError(msg)

    # A bool element of a sequence with an integer (e.g., (3, True)) is
    # converted to an integer array, so it is checked before conversion.
    items = value if isinstance(value, (list, tuple)) else (value,)
    if (array.dtype.kind not in 'iu'
            or any(isinstance(item, (bool, np.bool_)) for item in items)):
        raise TypeError(type_msg)

    # A uint64 value that does not fit in an int64 would wrap around.
    if array.dtype == np.uint64 and np.any(array > np.iinfo(np.int64).max):
        msg = f'{name} is too large, got {value!r}'
        raise ValueError(msg)

    value = np.broadcast_to(array, 2).astype(np.int64)
    check_pair(name, value, minimum=minimum, check_odd=check_odd)

    if upper_bound is not None:
        if len(upper_bound) != 2:
            msg = 'upper_bound must contain only 2 elements'
            raise ValueError(msg)
        clamped = np.minimum(value, upper_bound)
        if check_odd and np.any(clamped != value):
            # Clamping to an even bound can produce an even value.
            # Reduce a positive one to the next lower odd value.
            even = (clamped % 2 == 0) & (clamped > 0)
            clamped -= even
            new_value = tuple(int(val) for val in clamped)
            if np.any(even):
                msg = (f'{name!r} was clamped to the upper bound and '
                       f'reduced to {new_value} to keep odd values '
                       'for both axes')
            else:
                msg = f'{name!r} was clamped to the upper bound {new_value}'
            warnings.warn(msg, AstropyUserWarning)

        # A small upper bound can give a value that is below the
        # minimum or even (e.g., a bound of 0).
        value = clamped
        check_pair(name, value, minimum=minimum, check_odd=check_odd)

    return value


def check_pair(name, value, *, minimum, check_odd):
    """
    Check the odd-value and minimum requirements of an `as_pair` value.

    Parameters
    ----------
    name : str
        The name of the parameter, which is used in error messages.

    value : (2,) `~numpy.ndarray` of int
        The pair to check.

    minimum : int or `None`
        The smallest allowed value. If `None`, the values are not
        bounded below.

    check_odd : bool
        Whether to raise a `ValueError` if the values are not odd along
        both axes.

    Raises
    ------
    ValueError
        If a value is even when ``check_odd`` is `True`, or if a value
        is smaller than ``minimum``.
    """
    if check_odd and np.any(value % 2 != 1):
        msg = f'{name} must have an odd value for both axes'
        raise ValueError(msg)

    if minimum is not None and np.any(value < minimum):
        msg = (f'{name} must be >= {minimum}, '
               f'got {tuple(int(val) for val in value)}')
        raise ValueError(msg)


def validate_array(array, name, *, ndim=2, shape=None, ref_name='data'):
    """
    Validate the dimensionality and shape of an array.

    Parameters
    ----------
    array : array_like or `None`
        The array to validate. `None` is returned unchanged.

    name : str
        The name of the array used in the error messages.

    ndim : int or `None`, optional
        The required number of dimensions. If `None`, the number of
        dimensions is not checked.

    shape : tuple of int or `None`, optional
        The required shape. If `None`, the shape is not checked.

    ref_name : str, optional
        The name of the array that defines ``shape``, used in the error
        message.

    Returns
    -------
    array : `~numpy.ndarray` or `None`
        The input array as an `~numpy.ndarray` (subclasses are
        preserved), or `None` if ``array`` is `None`.

    Raises
    ------
    ValueError
        If ``array`` does not have ``ndim`` dimensions (when ``ndim``
        is not `None`) or does not have the required ``shape``.
    """
    if array is None:
        return None

    array = np.asanyarray(array)
    if ndim is not None and array.ndim != ndim:
        msg = f'{name} must be a {ndim}D array'
        raise ValueError(msg)
    if shape is not None and array.shape != tuple(shape):
        msg = f'{name} must have the same shape as {ref_name}'
        raise ValueError(msg)
    return array


def validate_plain_array(value, name):
    """
    Convert an input to an array of real numbers, rejecting inputs that
    would lose their mask or unit in the conversion.

    Parameters
    ----------
    value : array_like
        The value to validate.

    name : str
        The name of the value used in the error message.

    Returns
    -------
    result : `~numpy.ndarray`
        The input as a plain array.

    Raises
    ------
    TypeError
        If ``value`` is a `~numpy.ma.MaskedArray`, an
        `~astropy.utils.masked.Masked` array, or a
        `~astropy.units.Quantity`, or if its values are not integers or
        floating-point numbers (e.g., bools or strings).
    """
    if isinstance(value, (np.ma.MaskedArray, Masked, u.Quantity)):
        msg = f'{name} must not be a masked array or a Quantity'
        raise TypeError(msg)
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu':
        msg = f'{name} must be an array of real numbers'
        raise TypeError(msg)
    return array


def validate_mask(mask, *, name='mask'):
    """
    Validate that a mask is a boolean array.

    Parameters
    ----------
    mask : array_like of bool or `None`
        The input mask, where `True` values indicate masked pixels.
        `~numpy.ma.nomask` is treated as `None`.

    name : str, optional
        The name of the mask used in the error message.

    Returns
    -------
    mask : `~numpy.ndarray` of bool or `None`
        The mask as a plain boolean array, or `None` if ``mask`` is
        `None` or `~numpy.ma.nomask`.

    Raises
    ------
    TypeError
        If ``mask`` does not have a boolean dtype.
    """
    if mask is None or mask is np.ma.nomask:
        return None

    # The asarray call demotes ndarray subclasses (e.g., a boolean
    # MaskedArray) to a plain array of the underlying data. A
    # nonboolean mask is rejected because it would be used as a fancy
    # index instead of a mask.
    mask = np.asarray(mask)
    if mask.dtype != bool:
        msg = f'{name} must be a boolean array'
        raise TypeError(msg)
    return mask


def mask_nonfinite(data, *, mask=None, name='data', warn=True):
    """
    Combine a mask with a mask of the nonfinite values of an array.

    The input ``mask`` is not validated. Its type and shape should be
    checked (e.g., with `validate_mask`) before calling this function.

    Parameters
    ----------
    data : `~numpy.ndarray` or `~astropy.units.Quantity`
        The input array. The mask of a `~numpy.ma.MaskedArray` is not
        used.

    mask : bool `~numpy.ndarray` or `None`, optional
        A boolean mask with the same shape as ``data``, where a `True`
        value indicates the corresponding element of ``data`` is
        masked. It is not modified.

    name : str, optional
        The name of ``data`` used in the warning message.

    warn : bool, optional
        Whether to emit an `~astropy.utils.exceptions.AstropyUserWarning`
        if ``data`` contains nonfinite values that ``mask`` does not
        already mask.

    Returns
    -------
    mask : bool `~numpy.ndarray` or `None`
        The input ``mask`` combined with a mask of the nonfinite (NaN
        or inf) values of ``data``. The input ``mask`` is returned
        unchanged if ``data`` has no nonfinite values that it does not
        already mask. `None` is returned if ``mask`` is `None` and all
        ``data`` values are finite.
    """
    nonfinite = ~np.isfinite(np.asarray(data))
    if mask is not None:
        nonfinite &= ~mask
    if not np.any(nonfinite):
        return mask

    if warn:
        msg = (f'Input {name} contains nonfinite values (NaN or inf) '
               'that were automatically masked.')
        warnings.warn(msg, AstropyUserWarning)

    if mask is None:
        return nonfinite
    return mask | nonfinite


def validate_table_columns(columns, allowed_columns, *,
                           deprecated_names=None):
    """
    Validate requested ``to_table()`` column names.

    This is a helper function for ``to_table`` methods that accept a
    ``columns`` keyword. It normalizes ``columns`` to a list and raises
    a `ValueError` if any requested name is not in ``allowed_columns``
    or ``deprecated_names``.

    Parameters
    ----------
    columns : str or list of str
        The requested column name(s).

    allowed_columns : iterable of str
        The allowed column names.

    deprecated_names : iterable of str, optional
        Deprecated column names (e.g., the keys of a class's
        ``_DEPRECATED_ATTRIBUTES`` mapping) that should still be
        accepted in addition to ``allowed_columns``.

    Returns
    -------
    table_columns : list of str
        ``columns`` normalized to a list of strings.

    Raises
    ------
    ValueError
        If any name in ``columns`` is not an allowed or deprecated
        column name.
    """
    table_columns = [columns] if isinstance(columns, str) else list(columns)

    allowed = set(allowed_columns)
    if deprecated_names is not None:
        allowed |= set(deprecated_names)

    invalid = [col for col in table_columns if col not in allowed]
    if invalid:
        msg = (f'Invalid column name(s): {invalid!r}. The allowed '
               f'column names are: {sorted(allowed)}.')
        raise ValueError(msg)

    return table_columns
