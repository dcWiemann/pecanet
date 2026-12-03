"""Circuit tableau: the linear circuit equations of an electrical model as one matrix.

The tableau collects the equations of Sparse Tableau Analysis (Hachtel, Brayton
and Gustavson, 1971) in one homogeneous linear system ``T z = 0``::

    B_G i_m = 0                                 KCL, one row per non-ground node
    B_G^T v_n - v_m = 0                         KVL, one row per component
    a_v v_m + a_i i_m + a_der der(x) = 0        one row per component except sources

over the vector of all circuit variables ``z = [v_n; v_m; i_m; der(x)]``: node
voltages, component voltages, component currents and the time derivatives of the
states (``B_G`` is the incidence matrix of the circuit graph, ``a_v``, ``a_i`` and
``a_der`` are the component coefficients, see
:class:`~pecanet.electrical.components.ComponentCoefficients`). ``T`` is called
the tableau matrix in the literature.

Fixing some variables as known (the states and inputs of the ODE) and solving
``T`` for all others expresses every circuit variable as a linear map of the
known ones, from which ElectricalODE takes its state-space matrices.

The numeric procedure uses numpy and scipy only. Every column and row carries a
label (:class:`TableauVariable`, :class:`TableauEquation`) so that the equations
can be rendered symbolically for debugging (:meth:`CircuitTableau.symbolic_equations`).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import qr
from scipy.linalg.lapack import dgecon, dgetrf, dgetrs

# Kinds of tableau variables (columns).
NODE_VOLTAGE = "v_n"
VOLTAGE = "v_m"
CURRENT = "i_m"
DERIVATIVE = "dx"
VARIABLE_KINDS = (NODE_VOLTAGE, VOLTAGE, CURRENT, DERIVATIVE)

#: Tableau variable kind of a component quantity (``Component.state_quantity`` etc.):
#: ``"v"`` is the component voltage, ``"i"`` the component current.
QUANTITY_KIND = {"v": VOLTAGE, "i": CURRENT}

_EPS = float(np.finfo(float).eps)

#: Smallest LU condition estimate (reciprocal 1-norm condition number of the
#: equilibrated system) for which :meth:`CircuitTableau.solve` trusts the LU
#: factorization without a rank test. The SVD rank test accepts systems down to a
#: reciprocal condition of about ``n * EPS``; the LAPACK estimate can be optimistic
#: by a small factor and 1- and 2-norm condition numbers differ by up to ``n``, so
#: the fast path keeps a wide margin (``sqrt(EPS)``, i.e. condition numbers below
#: 6.7e7). Equilibrated circuit tableaus are far better conditioned, so the SVD
#: only runs for singular or non-square tableaus.
_LU_RCOND_MIN = float(np.sqrt(_EPS))

#: Threshold of a null-space component (the null-space basis is orthonormal): a
#: variable or row whose component exceeds it takes part in a null-space direction.
_NULL_SPACE_TOL = float(np.sqrt(_EPS))

# Kinds of tableau equations (rows).
KCL = "KCL"
KVL = "KVL"
COMPONENT = "component"
REFERENCE = "reference"
CUTSET = "cutset"
CYCLE = "cycle"


@dataclass(frozen=True)
class TableauVariable:
    """One column of the tableau: a scalar circuit variable.

    Attributes:
        kind: ``"v_n"`` (node voltage), ``"v_m"`` (component voltage),
            ``"i_m"`` (component current) or ``"dx"`` (state derivative).
        owner: Name of the junction (``v_n``) or component (all other kinds).
        phase: Phase index.
        name: Variable identifier, the name of the matching sympy variable of the
            junction or component (e.g. ``"model__R1__i"``); ``"der(<state>)"``
            for a state derivative.
    """

    kind: str
    owner: str
    phase: int
    name: str


@dataclass(frozen=True)
class TableauEquation:
    """One row of the tableau.

    Attributes:
        kind: ``"KCL"`` (node), ``"KVL"`` (component), ``"component"`` (component
            equation), ``"reference"`` (``v_n = 0`` of an island's reference
            node, replacing its KCL row), ``"cutset"`` (the derivative of the KCL
            of an inductor cut set, which determines the dependent inductor
            currents) or ``"cycle"`` (the derivative of the KVL of a capacitor
            loop, which determines a dependent capacitor voltage).
        owner: Name of the junction (KCL, reference, cutset: a node of the cut
            set's island) or component (cycle: the dependent capacitor; all
            others: the row's component).
        phase: Phase index.
    """

    kind: str
    owner: str
    phase: int

    @property
    def label(self) -> str:
        """Readable row label, e.g. ``"KVL R1[0]"``."""
        return f"{self.kind} {self.owner}[{self.phase}]"


class TableauSolution(NamedTuple):
    """Solution of the tableau for given known variables (:meth:`CircuitTableau.solve`).

    Attributes:
        G: Map ``z = G @ z_known`` of shape ``(len(variables), n_known)``; the rows
            of the known variables are unit rows. The rows of undetermined variables
            hold one particular solution.
        undetermined: Boolean mask over the variables, True for unknowns the
            equations do not determine, e.g. the split of a current between two
            closed parallel switches.
        implied: Matrix ``K`` of shape ``(n_implied, n_known)`` of the equations
            ``K @ z_known = 0`` that the circuit imposes on the known variables, e.g.
            ``I1 = 0`` for a current source that blocking diodes cut off (ElectricalODE's
            exhaustive diode search tests mode combinations with it). For known
            values that violate them, ``G`` satisfies all equations except the
            dropped ones.
    """

    G: np.ndarray
    undetermined: np.ndarray
    implied: np.ndarray


@dataclass
class CircuitTableau:
    """Tableau matrix ``T`` of a circuit with labelled columns and rows.

    ``T @ z = 0`` with ``z`` ordered as :attr:`variables` (columns) and one
    equation per entry of :attr:`equations` (rows).

    Attributes:
        T: Tableau matrix of shape ``(len(equations), len(variables))``.
        variables: Column labels.
        equations: Row labels.
    """

    T: np.ndarray
    variables: List[TableauVariable]
    equations: List[TableauEquation]
    _columns: Dict[Tuple[str, str, int], int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        """Index the columns by ``(kind, owner, phase)`` and check the shape."""
        if self.T.shape != (len(self.equations), len(self.variables)):
            raise ValueError(
                f"Tableau shape {self.T.shape} does not match "
                f"{len(self.equations)} equations x {len(self.variables)} variables"
            )
        self._columns = {(var.kind, var.owner, var.phase): idx for idx, var in enumerate(self.variables)}

    def column(self, kind: str, owner: str, phase: int = 0) -> int:
        """Column index of a variable.

        Args:
            kind: Variable kind (one of :data:`VARIABLE_KINDS`).
            owner: Junction or component name.
            phase: Phase index.

        Raises:
            KeyError: If the tableau has no such variable (e.g. the voltage of a
                ground node, which is 0 and not a variable).
        """
        try:
            return self._columns[(kind, str(owner), phase)]
        except KeyError:
            raise KeyError(f"Tableau has no variable ({kind}, {owner}, phase {phase})") from None

    def solve(self, known: Sequence[int], required: Optional[Sequence[int]] = None) -> TableauSolution:
        """Express every variable as a linear map of the known variables.

        Splits ``T z = 0`` into ``T_u z_u + T_k z_k = 0`` and solves for the
        unknowns: ``z_u = -T_u^-1 T_k z_k``. Rows and columns are equilibrated
        first. A square, well-conditioned ``T_u`` (the normal case) is solved by
        LU; otherwise an SVD decides the rank:

        - Surplus rows (dependent rows such as the KVL rows of two closed parallel
          switches) are dropped (:meth:`_rows_to_keep`), which is exact for known
          values that satisfy the equations the dropped rows imply
          (:attr:`TableauSolution.implied`).
        - Unknowns that the equations do not determine (e.g. the split of a current
          between two closed parallel switches) are allowed unless they are
          ``required``; they get one particular solution and are flagged in
          :attr:`TableauSolution.undetermined`.

        Args:
            known: Column indices of the known variables, in the order of the
                columns of the returned map.
            required: Column indices of the variables that must be determined
                (e.g. the state derivatives and outputs); ``None`` requires all.

        Returns:
            The :class:`TableauSolution` with the map ``G`` (``z = G @ z_known``).

        Raises:
            ValueError: If a required variable is not determined by the equations
                (the message names all undetermined variables).
        """
        known = np.asarray(known, dtype=int).reshape(-1)
        n_vars = len(self.variables)
        is_unknown = np.ones(n_vars, dtype=bool)
        is_unknown[known] = False
        unknown = np.flatnonzero(is_unknown)
        T_u = self.T[:, unknown]
        T_k = self.T[:, known]

        G = np.zeros((n_vars, known.size), dtype=float)
        G[known, np.arange(known.size)] = 1.0
        undetermined = np.zeros(n_vars, dtype=bool)
        if unknown.size == 0:
            return TableauSolution(G, undetermined, T_k[np.any(T_k != 0.0, axis=1)])

        # Equilibrate rows, then columns, by powers of two (exact): component
        # values span many decades (e.g. 1/C = 1e15), and an unscaled rank test
        # relative to the largest singular value would report such a tableau as
        # singular. The scaled system is D_r T_u D_c y = -D_r T_k with z_u = D_c y.
        row_scale = _power_of_two_scale(np.abs(T_u).max(axis=1))
        T_s = T_u * row_scale[:, None]
        col_scale = _power_of_two_scale(np.abs(T_s).max(axis=0))
        T_s = T_s * col_scale[None, :]
        rhs = -T_k * row_scale[:, None]
        no_implied = np.zeros((0, known.size), dtype=float)

        n_rows, n_unknown = T_s.shape
        if n_rows == n_unknown:
            y = _solve_well_conditioned(T_s, rhs)
            if y is not None:
                G[unknown] = y * col_scale[:, None]
                return TableauSolution(G, undetermined, no_implied)

        u, singular_values, vh = np.linalg.svd(T_s, full_matrices=True)
        tol = (singular_values.max() if singular_values.size else 0.0) * max(T_s.shape) * _EPS
        rank = int(np.count_nonzero(singular_values > tol))
        left_null = u[:, rank:]
        right_null = vh[rank:]

        undetermined_local = np.zeros(n_unknown, dtype=bool)
        if right_null.shape[0]:
            undetermined_local = np.abs(right_null).max(axis=0) > _NULL_SPACE_TOL
        required_local = np.ones(n_unknown, dtype=bool) if required is None else np.isin(unknown, required)
        if np.any(undetermined_local & required_local):
            names = [self.variables[unknown[idx]].name for idx in np.flatnonzero(undetermined_local)]
            raise ValueError(
                f"Could not solve circuit equations: {n_rows} equations determine only {rank} of "
                f"{n_unknown} unknowns; undetermined variables: {names}"
            )

        # Fix one undetermined unknown per null-space direction at zero (a
        # particular solution) and keep a regular square subsystem.
        basic = np.arange(n_unknown)
        if right_null.shape[0]:
            _, _, pivots = qr(right_null, pivoting=True, mode="economic")
            basic = np.setdiff1d(basic, pivots[:right_null.shape[0]])
        rows = self._rows_to_keep(u_left_null=left_null) if n_rows > rank else np.arange(n_rows)
        y = np.zeros((n_unknown, known.size), dtype=float)
        y[basic] = np.linalg.solve(T_s[np.ix_(rows, basic)], rhs[rows])
        G[unknown] = y * col_scale[:, None]
        undetermined[unknown[undetermined_local]] = True
        return TableauSolution(G, undetermined, _implied_equations(left_null, rhs))

    def _rows_to_keep(self, u_left_null: np.ndarray) -> np.ndarray:
        """Rows of a full-column-rank tableau with surplus rows that form a regular square system.

        ``u_left_null`` spans the left null space (one column per surplus row):
        each column combines rows into ``0 = 0`` in the unknowns, i.e. into an
        identity or an equation in the known variables only
        (:attr:`TableauSolution.implied`). One row per such combination is dropped, chosen so that the dropped
        rows are independent within the left null space (pivoted QR). Topological
        rows (KCL, KVL) are dropped preferably, cut-set and cycle rows never: each
        is the only equation that determines a dependent state's derivative.
        """
        n_rows, n_drop = u_left_null.shape
        kinds = np.array([equation.kind for equation in self.equations])
        topological = np.flatnonzero(np.isin(kinds, (KCL, KVL)))
        droppable = np.flatnonzero(~np.isin(kinds, (CUTSET, CYCLE)))
        for candidates in (topological, droppable):
            if candidates.size < n_drop:
                continue
            _, r, pivots = qr(u_left_null[candidates].T, pivoting=True, mode="economic")
            diagonal = np.abs(np.diag(r))[:n_drop]
            if diagonal.size == n_drop and diagonal.min() > np.sqrt(np.finfo(float).eps) * diagonal.max():
                dropped = candidates[pivots[:n_drop]]
                return np.setdiff1d(np.arange(n_rows), dropped)
        raise ValueError("Could not solve circuit equations: no regular subset of the tableau rows found")

    def symbolic_variables(self) -> List[Any]:
        """Plain ``sympy.Symbol`` objects named after the columns (for display only)."""
        import sympy

        return [sympy.Symbol(var.name) for var in self.variables]

    def symbolic_equations(self, symbols: Optional[Sequence[Any]] = None) -> List[Any]:
        """The rows of ``T z`` as sympy expressions, each standing for ``expr = 0`` (for display only).

        Args:
            symbols: Sympy object of each column, in column order; defaults to
                :meth:`symbolic_variables`.

        Returns:
            One expression per row, in the order of :attr:`equations`.
        """
        return symbolic_rows(self.T, self.symbolic_variables() if symbols is None else symbols)

    def describe(self, symbols: Optional[Sequence[Any]] = None) -> str:
        """Readable listing of the equations, one ``label: expr = 0`` per line (for debugging).

        Args:
            symbols: Sympy object of each column, see :meth:`symbolic_equations`.
        """
        lines = [
            f"{equation.label}: {expr} = 0"
            for equation, expr in zip(self.equations, self.symbolic_equations(symbols))
        ]
        return "\n".join(lines)


def _solve_well_conditioned(T: np.ndarray, rhs: np.ndarray) -> Optional[np.ndarray]:
    """Solve the square system ``T y = rhs`` by LU if it is well conditioned.

    Returns:
        ``y``, or ``None`` if ``T`` is singular or its LAPACK condition estimate
        is below ``_LU_RCOND_MIN`` (the caller then decides the rank by SVD).
    """
    lu, pivots, info = dgetrf(T)
    if info != 0:
        return None
    rcond, info = dgecon(lu, np.abs(T).sum(axis=0).max(), norm="1")
    if info != 0 or not rcond > _LU_RCOND_MIN:
        return None
    if rhs.shape[1] == 0:
        return np.zeros((T.shape[0], 0), dtype=float)
    y, info = dgetrs(lu, pivots, rhs)
    return y if info == 0 else None


def _implied_equations(left_null: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Equations ``K z_known = 0`` the dependent rows impose on the known variables.

    Each left-null vector ``l`` of the scaled unknown block combines the rows into
    ``0 = l^T rhs z_known``. Components of ``l`` below ``_NULL_SPACE_TOL`` are the
    rounding noise of the computed null space (the same tolerance decides the
    undetermined variables) and are set to zero first; otherwise a noise component
    on a row with known variables would turn an identity into a spurious equation.
    Entries within rounding of zero, relative to the terms they were summed from,
    are set to zero, and all-zero rows (identities such as the KVL loop of two
    closed parallel switches) are dropped.
    """
    combination = np.where(np.abs(left_null) > _NULL_SPACE_TOL, left_null, 0.0)
    implied = combination.T @ rhs
    noise = np.abs(implied) <= max(left_null.shape) * _EPS * (np.abs(combination).T @ np.abs(rhs))
    implied[noise] = 0.0
    return implied[np.any(implied != 0.0, axis=1)]


def _power_of_two_scale(magnitudes: np.ndarray) -> np.ndarray:
    """Scale factors ``2^k`` that bring each magnitude near 1 (1 for zero magnitudes).

    Powers of two scale floating-point numbers without rounding.
    """
    scale = np.ones_like(magnitudes, dtype=float)
    nonzero = magnitudes > 0.0
    scale[nonzero] = np.exp2(-np.round(np.log2(magnitudes[nonzero])))
    return scale


def symbolic_rows(coefficients: np.ndarray, variables: Sequence[Any]) -> List[Any]:
    """Rows of ``coefficients @ variables`` as sympy expressions (for display only).

    Coefficients of exactly +1 and -1 are kept as integers and zero terms are
    dropped, so that e.g. a closed switch yields the bare variable ``v``.

    Args:
        coefficients: Matrix of shape ``(n_rows, len(variables))``.
        variables: Sympy objects of the columns.

    Returns:
        One sympy expression per row.
    """
    import sympy

    rows = []
    for row in np.atleast_2d(np.asarray(coefficients, dtype=float)):
        terms = []
        for coeff, var in zip(row, variables):
            if coeff == 0.0:
                continue
            if coeff == 1.0:
                terms.append(var)
            elif coeff == -1.0:
                terms.append(-var)
            else:
                terms.append(sympy.Float(float(coeff)) * var)
        rows.append(sympy.Add(*terms) if terms else sympy.Integer(0))
    return rows
