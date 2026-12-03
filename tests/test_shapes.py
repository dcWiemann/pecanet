import numpy as np
import pytest

from pecanet.control.shapes import infer_shape, is_shape_spec, normalize_shape_list


@pytest.mark.parametrize(
    "value, expected",
    [
        (3.0, (1,)),
        (np.array(2.0), (1,)),
        ([5.0], (1,)),
        ([[5.0]], (1, 1)),  # a one-element matrix keeps its shape
        (np.zeros((1, 3)), (1, 3)),
        ([1.0, 2.0, 3.0], (3,)),
        ([[1, 2], [3, 4], [5, 6]], (3, 2)),
        (np.zeros((2, 3, 4)), (2, 3, 4)),
    ],
)
def test_infer_shape(value, expected):
    """A scalar has shape (1,); arrays keep their shape."""
    assert infer_shape(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (-1, -1),
        (np.int64(-1), -1),
        (3, [(3,)]),
        ((2, 3), [(2, 3)]),
        ([2, 3], [(2, 3)]),  # a flat list of ints is one shape
        ([(2,), (3, 1)], [(2,), (3, 1)]),
        ([2, (3, 1)], [(2,), (3, 1)]),
        (((2,), [3]), [(2,), (3,)]),  # a tuple of shapes is one shape per port, too
        ((2, (3, 1)), [(2,), (3, 1)]),
        ((np.int64(2), 3), [(2, 3)]),
        ([], []),
    ],
)
def test_normalize_shape_list(value, expected):
    """Shape specifications become one tuple of Python ints per port; -1 stays the 'not known yet' sentinel."""
    result = normalize_shape_list(value)
    assert result == expected
    assert result == -1 or all(type(dim) is int for shape in result for dim in shape)


@pytest.mark.parametrize(
    "value, error, message",
    [
        (0, ValueError, "shape dimensions must be >= 1"),
        (-2, ValueError, "shape dimensions must be >= 1"),
        ((2, 0), ValueError, "shape dimensions must be >= 1"),
        ([2, 0], ValueError, "shape dimensions must be >= 1"),
        ([(2,), 0], ValueError, "shape dimensions must be >= 1"),
        ([(2, 0)], ValueError, "shape dimensions must be >= 1"),
        ((), ValueError, "shape tuples must have at least one dimension"),
        ([(), (2,)], ValueError, "shape tuples must have at least one dimension"),
        ([(1.5,), (2,)], TypeError, "shape dimensions must be integers"),
        (["a", (1,)], TypeError, "shape entries must be ints or sequences of ints"),
        (2.5, TypeError, "shape must be -1, an int, or a sequence of ints/tuples"),
        (np.array([2, 3]), TypeError, "shape must be -1, an int, or a sequence of ints/tuples"),
        (None, TypeError, "shape must be -1, an int, or a sequence of ints/tuples"),
    ],
)
def test_normalize_shape_list_rejects_invalid_specs(value, error, message):
    with pytest.raises(error, match=message):
        normalize_shape_list(value)


@pytest.mark.parametrize(
    "value, expected",
    [
        (3, True),
        ((2, 3), True),
        ([], True),
        ([2, 3], True),
        ([(2,), (3, 1)], True),
        (2.5, False),
        ([1.0, 2.0], False),
        (np.array([1, 2]), False),
        ([[1.0]], False),
        ([1, (2,)], False),
    ],
)
def test_is_shape_spec(value, expected):
    """An int, an int tuple, [], a flat int list or a list of int sequences is a shape.

    A mixed list such as [1, (2,)] is not recognised, although normalize_shape_list() accepts it.
    """
    assert is_shape_spec(value) is expected
