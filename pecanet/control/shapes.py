"""
Shapes of control ports and signals.

A shape is a tuple of positive dimensions: (1,) for a scalar, (3,) for a
vector, (2, 2) for a matrix. The shapes of a block's ports are kept as a
list with one shape per port, or as the sentinel -1 while they are not known
yet. ControlBlock, ControlSignal, ControlModel and ControlSimInfo share these
helpers.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple, Union

import numpy as np

Shape = Tuple[int, ...]
ShapeList = List[Shape]


def infer_shape(value: Any) -> Shape:
    """Return the shape of a value; a scalar has shape (1,)."""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return (1,)
    return tuple(int(dim) for dim in arr.shape)


def _is_int(value: Any) -> bool:
    """True for Python and NumPy integers (bool included)."""
    return isinstance(value, (int, np.integer))


def is_shape_spec(value: Any) -> bool:
    """
    Return True if value is written as a shape rather than as a value.

    True for an int, a tuple of ints, an empty list, a list of ints, or a list
    of lists/tuples of ints. A list that mixes ints and int tuples is not
    recognised, although normalize_shape_list() accepts it. ControlSignal uses
    this to tell a shape from a value whose shape is to be inferred.
    """
    if _is_int(value):
        return True
    if isinstance(value, tuple):
        return all(_is_int(dim) for dim in value)
    if isinstance(value, list):
        if not value:
            return True
        if all(_is_int(dim) for dim in value):
            return True
        if all(isinstance(item, (list, tuple)) for item in value):
            return all(all(_is_int(dim) for dim in item) for item in value)
    return False


def _dims(dims: Sequence[Any]) -> Shape:
    """Integer dimensions as a shape tuple; raises ValueError for a dimension below 1."""
    shape = tuple(int(dim) for dim in dims)
    if any(dim < 1 for dim in shape):
        raise ValueError("shape dimensions must be >= 1")
    return shape


def normalize_shape_list(value: Any) -> Union[int, ShapeList]:
    """
    Normalize a shape specification into a list of shapes, or the sentinel -1.

    Accepts -1 (not known yet); an int n (one port of shape (n,)); a tuple
    or list of ints (one port of that shape); or a tuple or list whose
    entries are ints or lists/tuples of ints (one shape per port). An empty
    list means no ports.

    Raises:
        TypeError: For unsupported types and non-integer dimensions.
        ValueError: For an empty tuple or shape entry, and for dimensions
            below 1.
    """
    if _is_int(value):
        if value == -1:
            return -1
        if value < 1:
            raise ValueError("shape dimensions must be >= 1")
        return [(int(value),)]
    if isinstance(value, tuple):
        if not value:
            raise ValueError("shape tuples must have at least one dimension")
        if all(_is_int(dim) for dim in value):
            return [_dims(value)]
        value = list(value)
    if not isinstance(value, list):
        raise TypeError("shape must be -1, an int, or a sequence of ints/tuples")
    if not value:
        return []
    if all(_is_int(dim) for dim in value):
        return [_dims(value)]
    shapes: ShapeList = []
    for item in value:
        if _is_int(item):
            shapes.append(_dims((item,)))
        elif isinstance(item, (list, tuple)):
            if not item:
                raise ValueError("shape tuples must have at least one dimension")
            if not all(_is_int(dim) for dim in item):
                raise TypeError("shape dimensions must be integers")
            shapes.append(_dims(item))
        else:
            raise TypeError("shape entries must be ints or sequences of ints")
    return shapes
