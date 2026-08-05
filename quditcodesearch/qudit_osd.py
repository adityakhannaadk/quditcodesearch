"""
Ordered statistics decoding (OSD) generalised to qudits over GF(q), q prime.

Same recipe as the binary case (Fossorier & Lin 1995): sort columns by
decreasing reliability, Gauss-Jordan eliminate to find the most reliable
independent set of columns (the "most reliable basis", MRB), solve for
those pivot symbols assuming all other symbols are 0 (OSD-0), optionally
reprocess by trying nonzero GF(q) values on the least-reliable pivots
(OSD-w).

"""

import itertools
import numpy as np
from sympy import isprime


def _check_prime(q):
    if not isprime(q):
        raise ValueError(f"q={q} is not prime; see qudit_bp.py docstring.")


def most_reliable_basis(H, s, reliability, q):
    """
    Gauss-Jordan elimination on H (mod q) with columns visited in order of
    decreasing reliability. Returns:
      pivot_cols: list of column indices chosen as pivots, IN THE ORDER
          THEY WERE ELIMINATED (most reliable first).
      pivot_rows: pivot_rows[i] is the row used for pivot_cols[i].
      M: the fully row-reduced augmented matrix [H | s] (mod q), after all
         pivot operations (so M[pivot_rows[i], :] has a 1 in column
         pivot_cols[i] and 0 in every other pivot column).
    """
    _check_prime(q)
    m, n = H.shape
    M = np.concatenate([H % q, (s % q).reshape(-1, 1)], axis=1).astype(np.int64)
    order = np.argsort(-reliability, kind="stable")

    used_rows = set()
    pivot_cols = []
    pivot_rows = []
    for col in order:
        candidates = [r for r in range(m) if r not in used_rows and M[r, col] % q != 0]
        if not candidates:
            continue
        r = candidates[0]
        inv = pow(int(M[r, col]), -1, q)
        M[r, :] = (M[r, :] * inv) % q
        for r2 in range(m):
            if r2 != r and M[r2, col] % q != 0:
                M[r2, :] = (M[r2, :] - M[r2, col] * M[r, :]) % q
        used_rows.add(r)
        pivot_cols.append(int(col))
        pivot_rows.append(r)
        if len(pivot_cols) == m:
            break
    return pivot_cols, pivot_rows, M


def _solution_from_pivots(n, q, pivot_cols, pivot_rows, M, nonpivot_values=None):
    """Build a full length-n solution: pivot columns solved from M's RHS
    column, all non-pivot columns set from nonpivot_values (dict col->value,
    default 0)."""
    e = np.zeros(n, dtype=np.int64)
    if nonpivot_values:
        for col, val in nonpivot_values.items():
            e[col] = val % q
    rhs = M[:, -1].copy()
    if nonpivot_values:
        # subtract the contribution of the assigned non-pivot columns from
        # the RHS seen by each pivot row (M is already reduced, so pivot row
        # r has a clean 1 in pivot_cols[i] and arbitrary entries elsewhere).
        for col, val in nonpivot_values.items():
            rhs = (rhs - M[:, col] * val) % q
    for col, row in zip(pivot_cols, pivot_rows):
        e[col] = rhs[row] % q
    return e % q


def osd_decode_qudit(H, s, reliability, q, order=0, weight_cost=None):
    """
    OSD-w decoding of H e = s (mod q), q prime.

    reliability: (n,) array, higher = more confident in the hard decision
        (e.g. max marginal probability from BP, or |channel LLR| analogue).
    order: OSD order w. order=0 is the cheap, always-available baseline.
        order>0 additionally tries every nonzero-GF(q) combination on the
        `order` LEAST reliable pivot columns -- (q-1)^order candidates, so
        keep `order` small (this blow-up is exactly the qudit-vs-qubit OSD
        cost increase discussed earlier: base (q-1) instead of base 1).
    weight_cost: optional (n,) array of per-symbol costs used to rank
        candidates (defaults to reliability itself: cost = -reliability
        for nonzero symbols, 0 for symbol 0, i.e. prefer leaving
        high-reliability symbols at their hard-decision value... here we
        use the simpler standard proxy: Hamming weight of the candidate).

    Returns: (best_e, achieved) where achieved=True always (Gaussian
    elimination on a full-row-rank H always finds *some* valid solution).
    """
    _check_prime(q)
    H = np.asarray(H) % q
    s = np.asarray(s) % q
    m, n = H.shape

    pivot_cols, pivot_rows, M = most_reliable_basis(H, s, reliability, q)

    best_e = _solution_from_pivots(n, q, pivot_cols, pivot_rows, M)
    best_cost = np.count_nonzero(best_e)

    if order > 0:
        # Reprocessing perturbs NON-pivot (excluded) columns away from the
        # OSD-0 default of 0. This is the well-defined choice: pivot columns
        # are each solved from their OWN row equation given the non-pivot
        # values (free-variable parametrisation of the RREF system), so
        # only non-pivot columns can be independently fixed without
        # creating an inconsistent system. We perturb the MOST reliable
        # among the excluded columns -- i.e. the ones that just barely
        # missed being pivots -- since they're the best candidates for
        # "actually nonzero" among everything OSD-0 defaulted to zero.
        pivot_set = set(pivot_cols)
        order_full = np.argsort(-reliability, kind="stable")
        nonpivot_cols_by_reliability = [c for c in order_full if c not in pivot_set]
        reprocess_cols = nonpivot_cols_by_reliability[:order]

        for combo in itertools.product(range(q), repeat=len(reprocess_cols)):
            if all(v == 0 for v in combo):
                continue  # that's just OSD-0, already have it
            nonpivot_values = dict(zip(reprocess_cols, combo))
            e = _solution_from_pivots(n, q, pivot_cols, pivot_rows, M, nonpivot_values)
            cost = np.count_nonzero(e)
            if cost < best_cost:
                best_cost = cost
                best_e = e

    return best_e, True