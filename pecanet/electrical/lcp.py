import numpy as np

EPS = float(np.finfo(float).eps)

# Dimensionless safety factor of every rounding allowance. The standard bound on the
# rounding error of a floating-point sum of k terms is (k / 2) EPS times the sum of
# their magnitudes; the factor covers that constant and the error growth over the few
# operations of a pivot or a small linear solve, with margin. It is the same for every
# problem and independent of the engine settings: the problem enters through the
# magnitudes and the number of terms passed to rounding_bound().
ROUNDING_FACTOR = 10.0


def rounding_bound(scale, n_terms):
    """Rounding allowance of values computed from terms of total magnitude ``scale``.

    Returns ``ROUNDING_FACTOR * n_terms * EPS * scale`` elementwise. ``scale`` is the
    sum of the magnitudes of the terms a value was computed from, so the allowance has
    the value's own unit and scales with the problem; ``n_terms`` is the number of
    terms or accumulated operations. A computed value within this allowance of zero
    cannot be told apart from zero in double precision.
    """
    return ROUNDING_FACTOR * max(int(n_terms), 1) * EPS * np.asarray(scale, dtype=float)


def mode_rounding_band(M, positive, z, q_scale, n_terms):
    """Rounding allowance of the slack of a fixed complementary pattern, entry by entry.

    Fixing the set ``C`` of positive ``z`` (``positive``) and its complement ``B``
    leaves ``z_C = -M[C,C]^-1 q[C]``, ``z_B = 0``, ``w_C = 0`` and
    ``w_B = M[B,C] z_C + q[B]``; the slack of the pattern is ``z_C`` together with
    ``w_B``. Row ``i`` of ``w = M z + q`` is a sum of the terms ``M[i,j] z_j`` and of
    the terms ``q[i]`` was computed from (total magnitude ``q_scale[i]``), so its
    rounding error is within ``rounding_bound(|M| |z| + q_scale, n_terms)``. That
    allowance carries over to ``z_C`` through ``|M[C,C]^-1|`` and from ``z_C`` to
    ``w_B`` through ``|M[B,C]|``.

    Args:
        M: LCP matrix, shape ``(n, n)``.
        positive: Boolean pattern, True where ``z`` is basic (``C``).
        z: Values of ``z`` for the pattern; only the entries in ``C`` are used.
        q_scale: Magnitude of the terms each ``q[i]`` was computed from; ``|q|``
            when ``q`` is exact data.
        n_terms: Number of terms per row, passed to :func:`rounding_bound`.

    Returns:
        Array of shape ``(n,)``: the allowance of ``z_i`` for ``i`` in ``C`` and of
        ``w_i`` for ``i`` in ``B``, each in the unit of that entry.
    """
    M = np.asarray(M, dtype=float)
    positive = np.asarray(positive, dtype=bool).reshape(-1)
    idx_c = np.flatnonzero(positive)
    idx_b = np.flatnonzero(~positive)
    z_abs = np.zeros(positive.size, dtype=float)
    z_abs[idx_c] = np.abs(np.asarray(z, dtype=float).reshape(-1)[idx_c])
    band_w = rounding_bound(np.abs(M) @ z_abs + np.asarray(q_scale, dtype=float).reshape(-1), n_terms)
    band = band_w.copy()
    if idx_c.size:
        M_cc = M[np.ix_(idx_c, idx_c)]
        try:
            inv = np.linalg.inv(M_cc)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(M_cc)
        band[idx_c] = np.abs(inv) @ band_w[idx_c]
        if idx_b.size:
            band[idx_b] = band_w[idx_b] + np.abs(M[np.ix_(idx_b, idx_c)]) @ band[idx_c]
    return band


class LCP:
    """
    Solve the Linear Complementarity Problem (LCP):
        find z >= 0, w = M z + q >= 0, and z^T w = 0
    using Lemke's algorithm with an optional warm-start basis from z_init.

    The solver has no absolute tolerance. Alongside the tableau it carries a running
    magnitude bound: for every entry the sum of the magnitudes of the terms combined
    into it, starting from the absolute values of the data and propagated by every
    pivot. An entry counts as zero, and a basic variable as non-negative, within
    :func:`rounding_bound` of its magnitude bound. The bound has the entry's own unit,
    so the decisions do not depend on the units or the scale of ``M`` and ``q``
    (scaling ``M`` and ``q`` scales the solution and leaves the pivots unchanged).
    """

    def __init__(self, M: np.ndarray, q: np.ndarray, z_init=None, max_iter=100000):
        M = np.asarray(M, dtype=float)
        q = np.asarray(q, dtype=float).reshape(-1)

        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError("M must be a square matrix.")
        if q.shape[0] != M.shape[0]:
            raise ValueError("q must have the same dimension as M.")

        self.M = M
        self.q = q
        self.n = M.shape[0]
        self.max_iter = max_iter
        self._n_ops = 0  # pivots performed on the current tableau (rounding allowance)

        if z_init is None:
            self.z_init = np.zeros(self.n, dtype=bool)
        else:
            zi = np.array(z_init, dtype=bool).reshape(-1)
            if zi.size != self.n:
                raise ValueError("z_init must be a boolean list/array of length n.")
            self.z_init = zi

    # --- internal helpers -------------------------------------------------

    @staticmethod
    def _complement(idx, n):
        # indices: 0..n-1 are w, n..2n-1 are z, 2n is artificial (t)
        if idx < n:      # w_i
            return idx + n
        elif idx < 2*n:  # z_i
            return idx - n
        else:            # t has no complement (return itself)
            return idx

    def _allowance(self, scale):
        """Rounding allowance of tableau values with magnitude bound ``scale``."""
        return rounding_bound(scale, self._n_ops + 1)

    def _pivot(self, T, b, S, Sb, row, col):
        """Pivot on ``T[row, col]``, propagating the magnitude bounds ``S`` and ``Sb``.

        ``S`` and ``Sb`` are the magnitude bounds of ``T`` and ``b``. The pivot row
        is divided by the pivot element ``p`` and eliminated from every other row.
        The bounds follow the first-order error propagation of these operations:
        dividing ``a`` by ``p`` gives ``(S_a + |a / p| S_p) / |p|`` and subtracting
        ``f`` times the pivot row gives ``S_r + |f| S_row + S_f |row|``. The pivot
        column becomes an exact unit vector, so its bounds are reset to zero.
        """
        pivot_val = T[row, col]
        s_pivot = S[row, col]
        if abs(pivot_val) <= self._allowance(s_pivot):
            raise RuntimeError("Numerical pivot breakdown: pivot element is within rounding of zero.")
        abs_pivot = abs(pivot_val)
        # Normalize pivot row
        T[row, :] = T[row, :] / pivot_val
        b[row] = b[row] / pivot_val
        S[row, :] = (S[row, :] + np.abs(T[row, :]) * s_pivot) / abs_pivot
        Sb[row] = (Sb[row] + abs(b[row]) * s_pivot) / abs_pivot
        # Eliminate in other rows
        m = T.shape[0]
        for r in range(m):
            if r == row:
                continue
            factor = T[r, col]
            if factor != 0.0:
                s_factor = S[r, col]
                T[r, :] -= factor * T[row, :]
                b[r] -= factor * b[row]
                S[r, :] += abs(factor) * S[row, :] + s_factor * np.abs(T[row, :])
                Sb[r] += abs(factor) * Sb[row] + s_factor * abs(b[row])
        S[:, col] = 0.0
        self._n_ops += 1

    def _choose_leaving_row(self, col, T, b, S, Sb, basis):
        """
        Minimum ratio test: among rows where the column entry is positive beyond its
        rounding allowance, choose argmin(b_i / T[i,col]).

        Ties are broken by Lemke's rule: if the row of the artificial variable is
        among the rows whose ratio is within rounding of the minimum, it leaves, which
        makes the next basis complementary (a solution). Otherwise the smallest ratio,
        then the smallest row index. Without that rule a degenerate LCP (e.g. two
        antiparallel diodes: when one conducts, the other has zero current and zero
        voltage) can let another variable leave in the artificial variable's place
        and end in ray termination although the LCP has a solution.

        Return None if no eligible row.
        """
        candidates = []
        for i in range(self.n):
            a = T[i, col]
            if a > self._allowance(S[i, col]):
                ratio = b[i] / a
                # Rounding allowance of the ratio, from those of b_i and a
                tol = (self._allowance(Sb[i]) + abs(ratio) * self._allowance(S[i, col])) / a
                candidates.append((ratio, i, tol))
        if not candidates:
            return None
        candidates.sort(key=lambda x: (x[0], x[1]))
        best_ratio, best_row, best_tol = candidates[0]
        artificial = 2 * self.n
        for ratio, row, tol in candidates:
            if basis[row] == artificial and ratio - best_ratio <= tol + best_tol:
                return row
        return best_row

    def _extract_solution(self, b, Sb, basis):
        """Read ``(w, z)`` off the basis and check it within the rounding allowances.

        Basic values within their allowance of zero are returned as exact zeros. The
        solution is rejected when a value is negative beyond its allowance or when
        ``w = M z + q`` is violated by more than twice the allowances of ``w`` and
        ``z`` (propagated through ``M``; zeroing a value moves it by up to its
        allowance) plus the rounding of evaluating the residual.

        Returns:
            ``(w, z, None)`` for an accepted solution, or ``(None, None, reason)``.
        """
        n = self.n
        x = np.zeros(2*n + 1)
        s = np.zeros(2*n + 1)
        for i in range(n):
            x[basis[i]] = b[i]
            s[basis[i]] = Sb[i]
        w, z = x[0:n], x[n:2*n]
        eps_w, eps_z = self._allowance(s[0:n]), self._allowance(s[n:2*n])

        if np.any(w < -eps_w) or np.any(z < -eps_z):
            return None, None, "negative basic variable beyond rounding"
        w = np.where(np.abs(w) <= eps_w, 0.0, w)
        z = np.where(np.abs(z) <= eps_z, 0.0, z)

        M_abs = np.abs(self.M)
        residual = np.abs(w - (self.M @ z + self.q))
        allowed = 2.0 * (eps_w + M_abs @ eps_z) + rounding_bound(
            M_abs @ np.abs(z) + np.abs(self.q) + np.abs(w), n + 2
        )
        if np.any(residual > allowed):
            return None, None, "w != Mz + q beyond rounding"
        return w, z, None

    # --- main solver ------------------------------------------------------

    def solve(self):
        """
        Returns:
            Tuple of (w, z, info) where:
            - w, z: numpy arrays (solution); values within rounding of zero are exact zeros
            - info: dict with solver diagnostics
        Raises:
            RuntimeError on failure (e.g., ray termination).
        """

        n = self.n
        M = self.M
        q = self.q.copy()
        self._n_ops = 0

        # Initialize info dict to track solver diagnostics
        info = {
            'converged': False,
            'pivots': 0,
            'complementarity': 0.0,
            'termination_reason': None,
            'warm_start_used': False,
            'warm_start_feasible': False
        }

        # Trivial feasible solution (exact: q is data, not a computed value)
        if np.all(q >= 0.0):
            z = np.zeros(n)
            w = q.copy()
            info['converged'] = True
            info['termination_reason'] = 'trivial_solution'
            info['complementarity'] = np.dot(w, z)
            return w, z, info

        # Build tableau for: w - M z = q
        # Columns ordered as [w(0..n-1), z(0..n-1), t], with t column initially 0
        T = np.zeros((n, 2*n + 1), dtype=float)
        # w columns = I
        T[:, 0:n] = np.eye(n)
        # z columns = -M
        T[:, n:2*n] = -M
        # t column (artificial) will be -1 for standard Lemke start
        T[:, 2*n] = 0.0

        b = q.copy()

        # Basis: one basic variable per row; we store its COLUMN index
        # Initialize from warm start: if z_init[i] is True, make z_i basic; else w_i
        basis = np.empty(n, dtype=int)
        for i in range(n):
            basis[i] = (n + i) if self.z_init[i] else i

        # Try to compute basic solution from warm start
        # Build B and solve B x_B = b; update rows by pivoting if basis not identity-like
        # For numerical stability and generality, we will pivot the tableau so that
        # in each row, the basis column has a 1 and others have 0 in that column.
        # Start by making sure the pivot entries are nonzero; if not feasible, fall back.

        def try_enforce_basis(basis, T, b, S, Sb):
            # Make the chosen basis columns into an identity via Gauss-Jordan
            used_rows = set()
            for r in range(n):
                col = basis[r]
                # Find a row with a nonzero (beyond rounding) entry in this column not yet used
                pivot_row = None
                if r not in used_rows and abs(T[r, col]) > self._allowance(S[r, col]):
                    pivot_row = r
                else:
                    for rr in range(n):
                        if rr in used_rows:
                            continue
                        if abs(T[rr, col]) > self._allowance(S[rr, col]):
                            pivot_row = rr
                            break
                if pivot_row is None:
                    return False  # cannot realize this basis in current tableau
                # If pivot_row != r, swap rows
                if pivot_row != r:
                    T[[r, pivot_row], :] = T[[pivot_row, r], :]
                    S[[r, pivot_row], :] = S[[pivot_row, r], :]
                    b[[r, pivot_row]] = b[[pivot_row, r]]
                    Sb[[r, pivot_row]] = Sb[[pivot_row, r]]
                # Pivot
                self._pivot(T, b, S, Sb, r, col)
                used_rows.add(r)
            return True

        # Magnitude bounds of the data: the absolute values themselves
        T_copy, b_copy = T.copy(), b.copy()
        S_copy, Sb_copy = np.abs(T), np.abs(b)
        warm_basis_realized = try_enforce_basis(basis.copy(), T_copy, b_copy, S_copy, Sb_copy)

        if not warm_basis_realized:
            # Warm basis not directly realizable; revert to standard starting basis W
            info['warm_start_used'] = True
            info['warm_start_feasible'] = False
            basis = np.arange(n, dtype=int)  # w basic
            self._n_ops = 0
            T_copy, b_copy = T.copy(), b.copy()
            S_copy, Sb_copy = np.abs(T), np.abs(b)
            try_enforce_basis(basis.copy(), T_copy, b_copy, S_copy, Sb_copy)
        else:
            # Track if warm start was attempted (non-trivial z_init)
            if np.any(self.z_init):
                info['warm_start_used'] = True

        # Check feasibility (b >= 0 within rounding); if infeasible, do Lemke init with artificial t
        if np.any(b_copy < -self._allowance(Sb_copy)):
            # Rebuild from clean tableau with W basic
            if info['warm_start_used']:
                info['warm_start_feasible'] = False
            self._n_ops = 0
            T = np.zeros((n, 2*n + 1), dtype=float)
            T[:, 0:n] = np.eye(n)
            T[:, n:2*n] = -M
            T[:, 2*n] = -1.0  # artificial column
            b = q.copy()
            S, Sb = np.abs(T), np.abs(b)
            basis = np.arange(n, dtype=int)  # start with w basic
            # Make basis identity
            for i in range(n):
                self._pivot(T, b, S, Sb, i, basis[i])
                info['pivots'] += 1

            # Enter artificial variable t, pick row with most negative b
            r = int(np.argmin(b))
            self._pivot(T, b, S, Sb, r, 2*n)    # pivot t into basis at row r
            info['pivots'] += 1
            basis[r] = 2*n               # t is now basic at row r
            entering = self._complement(r, n)  # complement of leaving w_r is z_r
        else:
            # Warm-start feasible; check if it's already a valid LCP solution
            if info['warm_start_used']:
                info['warm_start_feasible'] = True
            T, b, S, Sb = T_copy, b_copy, S_copy, Sb_copy

            # The warm basis is complementary by construction, so a feasible one is a
            # solution unless the extraction check rejects it
            w_warm, z_warm, _ = self._extract_solution(b, Sb, basis)
            if w_warm is not None:
                info['converged'] = True
                info['termination_reason'] = 'success'
                info['complementarity'] = np.dot(w_warm, z_warm)
                return w_warm, z_warm, info

            # Warm start is not a valid solution yet, continue with Lemke's algorithm
            # Choose a nondegenerate starting entering variable:
            # pick any basic variable and start with its complement
            entering = self._complement(basis[0], n)

        # Main Lemke loop
        it = 0
        while it < self.max_iter:
            it += 1

            if entering == 2*n:
                # Artificial left the basis: we found a complementary feasible solution
                break

            # Determine leaving row using minimum ratio test on 'entering' column
            row = self._choose_leaving_row(entering, T, b, S, Sb, basis)
            if row is None:
                info['termination_reason'] = 'ray_termination'
                info['pivots'] = it
                raise RuntimeError("Ray termination: LCP appears infeasible (no eligible pivot).")

            # Pivot
            self._pivot(T, b, S, Sb, row, entering)
            info['pivots'] += 1
            leaving = basis[row]
            basis[row] = entering

            # Next entering is the complement of the leaving variable (w_i <-> z_i)
            entering = self._complement(leaving, n)

        if it >= self.max_iter:
            info['termination_reason'] = 'max_iterations'
            info['pivots'] = it
            raise RuntimeError("Maximum iterations exceeded.")

        # Extract solution: variables x = [w, z, t], but we only need w,z (nonbasic=0, basic=b_row)
        w, z, reason = self._extract_solution(b, Sb, basis)
        if w is None:
            info['termination_reason'] = 'numerical_error'
            raise RuntimeError(f"Post-check failed: {reason} (numerical issue).")

        # Compute complementarity
        info['complementarity'] = np.dot(w, z)

        # Mark as successful convergence
        info['converged'] = True
        info['termination_reason'] = 'success'

        return w, z, info

    # --- solution analysis methods ----------------------------------------

    def is_P_matrix(self) -> bool:
        """
        Check if M is a P-matrix (all principal minors are positive).

        A P-matrix guarantees unique solution for any q. A minor within rounding of
        zero does not count as positive; its scale is Hadamard's bound, the product
        of the row norms of the submatrix.

        Returns:
            bool: True if M is a P-matrix, False otherwise
        """
        n = self.n
        M = self.M

        # Check all 2^n - 1 principal minors (excluding empty set)
        for mask in range(1, 2**n):
            # Get indices of principal submatrix
            indices = [i for i in range(n) if mask & (1 << i)]

            # Extract principal submatrix
            submatrix = M[np.ix_(indices, indices)]

            # Check if determinant is positive beyond rounding
            det = np.linalg.det(submatrix)
            scale = np.prod(np.linalg.norm(submatrix, axis=1))
            if det <= rounding_bound(scale, len(indices)):
                return False

        return True

    def is_Q_matrix(self) -> bool:
        """
        Check if M is a Q-matrix (sufficient condition using principal minors).

        A Q-matrix guarantees existence of solution for any q.
        This implementation checks if all principal minors are non-negative
        (within rounding, scaled like in :meth:`is_P_matrix`), which is a
        sufficient (but not necessary) condition.

        Returns:
            bool: True if sufficient Q-matrix conditions are met, False otherwise
        """
        n = self.n
        M = self.M

        # Check if all principal minors are non-negative
        for mask in range(1, 2**n):
            indices = [i for i in range(n) if mask & (1 << i)]
            submatrix = M[np.ix_(indices, indices)]
            det = np.linalg.det(submatrix)
            scale = np.prod(np.linalg.norm(submatrix, axis=1))
            if det < -rounding_bound(scale, len(indices)):
                return False

        return True

    def check_solution_uniqueness(self, verbose: bool = False) -> dict:
        """
        Check existence and uniqueness of LCP solution by:
        1. Checking if M is a P-matrix (guarantees uniqueness)
        2. Checking if M is a Q-matrix (guarantees existence)
        3. Enumerating all 2^n complementary solutions

        A candidate pattern counts as a solution when its slack is non-negative and
        its ``w`` vanishes on the active set, both within the rounding allowance of
        :func:`mode_rounding_band`; two solutions are duplicates when they agree
        within their allowances.

        Args:
            verbose: If True, print detailed information

        Returns:
            dict with keys:
                'is_P_matrix': bool - M is a P-matrix (unique solution guaranteed)
                'is_Q_matrix': bool - M is a Q-matrix (solution exists)
                'num_solutions': int - number of valid complementary solutions found
                'solutions': list of (w, z) tuples - all valid solutions
                'is_unique': bool - True if exactly one solution exists
        """
        n = self.n
        M = self.M
        q = self.q

        # Check matrix properties
        is_P = self.is_P_matrix()
        is_Q = self.is_Q_matrix()

        if verbose:
            print(f"Matrix analysis:")
            print(f"  P-matrix (unique solution): {is_P}")
            print(f"  Q-matrix (solution exists): {is_Q}")
            print()

        # Find all complementary solutions by checking all 2^n combinations
        solutions = []

        for mask in range(2**n):
            # For each index i, if bit i is set, z_i is active (w_i = 0)
            # Otherwise w_i is active (z_i = 0)
            active_z = np.array([(mask & (1 << i)) != 0 for i in range(n)], dtype=bool)
            z_indices = [i for i in range(n) if active_z[i]]

            # Solve for the active z (rows where w = 0); inactive z are zero
            z_sol = np.zeros(n)
            if z_indices:
                A = M[np.ix_(z_indices, z_indices)]
                try:
                    z_sol[z_indices] = np.linalg.solve(A, -q[z_indices])
                except np.linalg.LinAlgError:
                    continue
            w_sol = M @ z_sol + q

            # Slack of the pattern (z on the active set, w elsewhere) and its allowance
            slack = np.where(active_z, z_sol, w_sol)
            band = mode_rounding_band(M, active_z, z_sol, np.abs(q), n + 1)
            w_allow = rounding_bound(np.abs(M) @ np.abs(z_sol) + np.abs(q), n + 1)

            # Valid if the slack is non-negative and w vanishes on the active set
            if np.all(slack >= -band) and np.all(np.abs(w_sol[active_z]) <= w_allow[active_z]):
                # Values within their allowance of zero are zero
                w_sol[active_z] = 0.0
                small = np.abs(slack) <= band
                z_sol[active_z & small] = 0.0
                w_sol[~active_z & small] = 0.0
                allow_z = np.where(active_z, band, 0.0)
                allow_w = np.where(active_z, 0.0, band)
                solutions.append((w_sol.copy(), z_sol.copy(), allow_w, allow_z))

                if verbose:
                    active_str = ''.join(['1' if active_z[i] else '0' for i in range(n)])
                    print(f"Solution {len(solutions)}: active_z = {active_str}")
                    print(f"  w = {w_sol}")
                    print(f"  z = {z_sol}")
                    print(f"  complementarity = {np.dot(w_sol, z_sol):.2e}")
                    print()

        # Remove duplicate solutions (patterns that agree within their allowances)
        unique_solutions = []
        unique_allowances = []
        for w, z, allow_w, allow_z in solutions:
            is_duplicate = False
            for (w_prev, z_prev), (allow_w_prev, allow_z_prev) in zip(unique_solutions, unique_allowances):
                if (np.all(np.abs(w - w_prev) <= allow_w + allow_w_prev)
                        and np.all(np.abs(z - z_prev) <= allow_z + allow_z_prev)):
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_solutions.append((w, z))
                unique_allowances.append((allow_w, allow_z))

        result = {
            'is_P_matrix': is_P,
            'is_Q_matrix': is_Q,
            'num_solutions': len(unique_solutions),
            'solutions': unique_solutions,
            'is_unique': len(unique_solutions) == 1
        }

        if verbose:
            print(f"Summary:")
            print(f"  Total complementary solutions found: {len(unique_solutions)}")
            print(f"  Solution is unique: {result['is_unique']}")

        return result
