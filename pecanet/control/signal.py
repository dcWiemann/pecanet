from __future__ import annotations

import ast
import operator
from typing import Any, Callable, Optional, Sequence, Tuple, Union
import sympy as sp

from pecanet.control.shapes import infer_shape, is_shape_spec, normalize_shape_list
from pecanet.control.sim_info import ControlSimInfo

#: Functions a signal expression string may call.
EXPRESSION_FUNCTIONS = {
    'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
    'exp': sp.exp, 'log': sp.log, 'sqrt': sp.sqrt,
}

#: Names a signal expression string may use as values: the time ``t`` and constants.
EXPRESSION_VALUES = {'pi': sp.pi, 'e': sp.E, 't': sp.Symbol('t')}

_BINARY_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def parse_expression(expr: str) -> sp.Expr:
    """Convert a signal expression string such as ``"sin(2*pi*t)"`` to a sympy expression.

    The string is never evaluated as code (expression strings come from circuit
    files, which may be untrusted): it is parsed to a syntax tree and the sympy
    expression is built from the tree, which may hold only

    - integer and float literals,
    - the names in ``EXPRESSION_VALUES`` (``t``, ``pi``, ``e``),
    - the operators ``+``, ``-``, ``*``, ``/`` and ``**``; ``^`` is read as ``**``
      (as ``sympify`` did, which parsed these strings earlier),
    - calls of the functions in ``EXPRESSION_FUNCTIONS`` with positional arguments.

    Raises:
        ValueError: The string is not a valid expression or uses anything else
            (other names, attribute access, subscripts, strings, keyword arguments, ...).
    """
    try:
        # Replaced in the text, not mapped from the syntax tree: Python's ``^`` binds
        # weaker than ``+``, so ``t^2 + 1`` would otherwise be ``t**(2 + 1)``.
        tree = ast.parse(expr.strip().replace('^', '**'), mode='eval')
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise ValueError(f"not a valid expression ({e})") from e
    return _build_expression(tree.body)


def _build_expression(node: ast.AST) -> sp.Expr:
    """Build the sympy expression of one syntax tree node of a signal expression."""
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise ValueError(f"unsupported literal {node.value!r}")
        return sp.sympify(node.value)
    if isinstance(node, ast.Name):
        if node.id in EXPRESSION_VALUES:
            return EXPRESSION_VALUES[node.id]
        if node.id in EXPRESSION_FUNCTIONS:
            raise ValueError(f"function '{node.id}' needs arguments")
        raise ValueError(f"unknown name '{node.id}' (allowed: {sorted(EXPRESSION_VALUES)})")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        return _BINARY_OPERATORS[type(node.op)](_build_expression(node.left), _build_expression(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_build_expression(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in EXPRESSION_FUNCTIONS:
            raise ValueError(f"unknown function (allowed: {sorted(EXPRESSION_FUNCTIONS)})")
        if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
            raise ValueError(f"function '{node.func.id}' takes positional arguments only")
        return EXPRESSION_FUNCTIONS[node.func.id](*[_build_expression(arg) for arg in node.args])
    raise ValueError(f"unsupported syntax ({type(node).__name__})")


class ControlSignal:
    """
    Represents a control signal connecting two control blocks.

    The optional expression field preserves the legacy u(t) behavior for sources.
    """

    def __init__(
        self,
        name: str,
        expression: Optional[Union[str, float, int, Callable]] = None,
        *,
        src_block_name: Optional[str] = None,
        dst_block_name: Optional[str] = None,
        src_port_name: Optional[str] = None,
        dst_port_name: Optional[str] = None,
        src_port_idx: Optional[int] = None,
        dst_port_idx: Optional[int] = None,
        dtype: Any = None,
        shape: Optional[Union[int, Sequence[int], Sequence[Tuple[int, ...]]]] = None,
        breaks_alg_loop: bool = False,
        sim_info: Optional[ControlSimInfo] = None,
    ):
        self.name = name
        self.expression = expression

        self.src_block_name = src_block_name
        self.dst_block_name = dst_block_name
        self.src_port_name = src_port_name
        self.dst_port_name = dst_port_name
        self.src_port_idx = src_port_idx
        self.dst_port_idx = dst_port_idx
        self.dtype = dtype
        self.shape = normalize_shape_list(shape) if shape is not None else -1
        self.breaks_alg_loop = breaks_alg_loop
        self.sim_info = sim_info

        self._compiled_func = self._compile_expression(expression) if expression is not None else None

    def _compile_expression(self, expr) -> Callable[[float], float]:
        """Compile expression for fast evaluation.

        A callable is used as it is and a number is a constant signal. A string is
        a function of the time ``t`` in the restricted syntax of ``parse_expression()``
        (e.g. ``"sin(2*pi*t)"``); it is not evaluated as Python code.

        Raises:
            ValueError: The string is not a valid expression, or the type is unsupported.
        """
        if callable(expr):
            return expr
        if isinstance(expr, (int, float)):
            return lambda t: float(expr)  # Constant signal
        if isinstance(expr, str):
            try:
                sympy_expr = parse_expression(expr)
                return sp.lambdify(EXPRESSION_VALUES['t'], sympy_expr, 'numpy')
            except Exception as e:
                raise ValueError(f"Cannot parse expression '{expr}': {e}") from e
        raise ValueError(f"Unsupported expression type: {type(expr)}")

    def set_sim_info(self, sim_info: ControlSimInfo) -> None:
        """Set the simulation info for this control signal."""
        self.sim_info = sim_info

    def set_inherited_shape(self, shape: Optional[Any] = None) -> None:
        """Set the inherited shape for this control signal."""
        if self.sim_info is None:
            raise ValueError("sim_info must be set to update inherited shape")

        if shape is None:
            return

        target = shape
        if is_shape_spec(target):
            normalized = normalize_shape_list(target)
        else:
            normalized = [infer_shape(target)]

        config_shape = self.shape
        if config_shape != -1:
            if is_shape_spec(config_shape):
                config_shape = normalize_shape_list(config_shape)
            else:
                config_shape = [infer_shape(config_shape)]

        if config_shape != -1 and normalized != config_shape:
            raise ValueError("shape does not match signal configuration")

        if self.sim_info.signal_shape is not None and normalized != self.sim_info.signal_shape:
            raise ValueError("shape does not match sim_info signal_shape")

        if normalized == -1:
            self.sim_info.signal_shape = None
            return

        self.sim_info.signal_shape = list(normalized)

    def evaluate(self, t: float) -> float:
        """Fast evaluation at time t."""
        if self._compiled_func is None:
            raise RuntimeError(f"No expression defined for signal '{self.name}'")
        return float(self._compiled_func(t))

    def __repr__(self) -> str:
        return (
            "ControlSignal("
            f"name='{self.name}', "
            f"expr='{self.expression}', "
            f"breaks_alg_loop={self.breaks_alg_loop}"
            ")"
        )
