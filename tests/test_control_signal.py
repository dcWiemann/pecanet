"""Tests for the expression strings of ControlSignal (pecanet/control/signal.py)."""
import math

import pytest
import sympy as sp

from pecanet.control import ControlSignal
from pecanet.control.signal import parse_expression


@pytest.mark.parametrize(
    "expression, t, expected",
    [
        ("sin(2*pi*t)", 0.25, 1.0),
        ("5", 3.0, 5.0),
        (" 2.5e-1*t ", 4.0, 1.0),
        ("exp(-t)*sqrt(4) + cos(0) - tan(0)", 0.0, 3.0),
        ("log(e**t)", 3.0, 3.0),
        ("+t - -t", 2.0, 4.0),
        ("1/4 + t/2", 1.0, 0.75),
    ],
)
def test_expression_string_is_evaluated_as_function_of_time(expression, t, expected):
    """The allowed syntax: numbers, t, pi, e, arithmetic and the listed functions."""
    signal = ControlSignal("sig", expression)

    assert math.isclose(signal.evaluate(t), expected, abs_tol=1e-12)


@pytest.mark.parametrize(
    "expression, t, expected",
    [
        ("-2*t^2 + 1/4", 2.0, -7.75),  # not -2*t**(2 + 1/4): `^` binds like `**`
        ("2^3^2", 0.0, 512.0),
        ("2*sin(pi*t)^2", 0.5, 2.0),
    ],
)
def test_expression_caret_is_a_power_with_the_precedence_of_a_power(expression, t, expected):
    """`^` is read as `**` (as sympify read it), including its precedence."""
    signal = ControlSignal("sig", expression)

    assert math.isclose(signal.evaluate(t), expected, abs_tol=1e-12)


def test_parse_expression_returns_the_sympy_expression():
    """Integer ratios stay exact and the only free symbol is t."""
    t = sp.Symbol("t")

    assert parse_expression("sin(2*pi*t)/3") == sp.sin(2 * sp.pi * t) / 3
    assert parse_expression("1/3") == sp.Rational(1, 3)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('true')",
        "__import__('pathlib').Path('{marker}').touch()",
        "open('{marker}', 'w')",
        "t.__class__",
        "(1).real",
        "t[0]",
        "[t][0]",
        "lambda: 1",
        "t if t else 1",
        "t == 1",
        "t and 1",
        "'text'",
        "True",
        "2j",
        "f*t",
        "max(t, 1)",
        "sin",
        "pi(2)",
        "sin(t, evaluate=False)",
        "sin(*[t])",
        "sin(1, 2)",
        "t; 1",
        "3!",
        "",
    ],
)
def test_expression_string_outside_the_allowed_syntax_is_rejected(expression, tmp_path):
    """Anything but the allowed syntax raises ValueError, and nothing is executed."""
    marker = tmp_path / "executed"

    with pytest.raises(ValueError, match="Cannot parse expression"):
        ControlSignal("sig", expression.format(marker=marker))

    assert not marker.exists()
