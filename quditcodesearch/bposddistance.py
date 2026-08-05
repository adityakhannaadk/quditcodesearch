"""
Replacement for `distance_test_qudit` (which solved an exact ILP with `mip`)
that instead uses BP-OSD as a fast, heuristic upper-bound estimator, per the
"augmented check matrix" method: any single successful decode of

    H_aug = [stab ; ell]     s_aug = [0,...,0, 1]

gives an e with stab @ e = 0 (mod q) (e commutes with every stabilizer,
i.e. lives in the normalizer) and ell . e = 1 (mod q) (e is NOT itself a
stabilizer -- it's a genuine representative of the logical class dual to
`ell`). So wt(e) is a valid upper bound on the minimum weight of that
logical class, REGARDLESS of whether BP-OSD found the true minimum. Doing
this over many random trials and keeping the smallest weight seen tightens
the bound; it can never prove a matching lower bound (see the earlier
discussion: this is a "reducing upper bound" method, not a certificate).

Matches the original function's interface as closely as possible:
`logicOp` is a single logical operator (same as before); the docstring tip
in the original code -- "add random stabilizer to logicOp, this greatly
enhances stability and convergence" -- is implemented directly here as
the per-trial randomisation.
"""

import time
import numpy as np
from sympy import isprime

from qudit_bp import bp_decode_qudit, symmetric_qudit_prior
from qudit_osd import osd_decode_qudit


def distance_upper_bound_bposd_qudit(
    stab,
    logicOp,
    qudit,
    num_trials=200,
    max_iter=30,
    osd_order=0,
    p_search=0.5,
    max_time=None,
    verbose=False,
):
    """
    BP-OSD based upper bound on the minimum weight of the logical class of
    `logicOp`, for a qudit stabilizer code over GF(qudit), qudit PRIME.

    stab: (m, n) array, stabilizer check matrix (rows mod qudit).
    logicOp: (n,) array, one representative logical operator.
    qudit: prime dimension q.
    num_trials: number of random restarts (random stabilizer offset +
        random BP priors each trial); the returned bound is the minimum
        weight found across all trials.
    max_iter: BP iterations per trial.
    osd_order: OSD reprocessing order (see qudit_osd.osd_decode_qudit;
        cost grows like q^osd_order, keep small).
    p_search: mean "error rate" used to generate random per-trial channel
        priors -- this has no physical meaning here (there's no real
        channel), it just controls how much BP trusts the all-zero
        default vs. exploring larger patterns. Values around 0.3-0.6 tend
        to give the most diverse candidate corrections.
    max_time: optional wall-clock budget in seconds; stops early (still
        returns the best bound found so far) if exceeded.

    Returns: (best_weight, best_e)
        best_weight: int, the smallest weight found (an UPPER BOUND on the
            true minimum weight of this logical class -- never a proof of
            optimality).
        best_e: the corresponding error pattern.
    """
    if not isprime(qudit):
        raise ValueError(
            f"qudit={qudit} is not prime; see qudit_bp.py docstring for why "
            f"this implementation (like the original ILP code's mod-qudit "
            f"arithmetic) requires it."
        )

    stab = np.asarray(stab) % qudit
    logicOp = np.asarray(logicOp) % qudit
    m, n = stab.shape
    assert logicOp.shape[0] == n

    start_time = time.time()
    best_weight = None
    best_e = None

    rng = np.random.default_rng()

    for trial in range(num_trials):
        if max_time is not None and (time.time() - start_time) > max_time:
            if verbose:
                print(f"[trial {trial}] time budget exceeded, stopping early")
            break

        # randomise the logical representative by a random stabilizer
        # combination -- exactly the "Tip" from the original code, now
        # applied per trial to diversify which representative of the
        # (large, degenerate) logical coset BP-OSD is asked to find.
        stab_coeffs = rng.integers(0, qudit, size=m)
        ell = (logicOp + stab_coeffs @ stab) % qudit

        H_aug = np.vstack([stab, ell])
        s_aug = np.zeros(m + 1, dtype=int)
        s_aug[-1] = 1

        # random per-trial priors: diversifies which low-weight
        # representative BP's message passing tends to settle into.
        p_trial = rng.uniform(max(0.05, p_search - 0.25), min(0.9, p_search + 0.25))
        priors = symmetric_qudit_prior(n, qudit, p_trial)

        decoding, marginals, converged = bp_decode_qudit(H_aug, s_aug, priors, qudit, max_iter=max_iter)

        if converged:
            e = decoding
        else:
            reliability = marginals.max(axis=1)
            e, _ = osd_decode_qudit(H_aug, s_aug, reliability, qudit, order=osd_order)

        # sanity: e must actually satisfy the augmented system (guaranteed
        # for the OSD branch by construction; check anyway for the BP
        # branch and as a general safety net)
        if not np.array_equal((H_aug @ e) % qudit, s_aug):
            continue

        w = int(np.count_nonzero(e))
        if verbose:
            print(f"[trial {trial}] p={p_trial:.2f} converged={converged} weight={w}")

        if best_weight is None or w < best_weight:
            best_weight = w
            best_e = e.copy()

    return best_weight, best_e