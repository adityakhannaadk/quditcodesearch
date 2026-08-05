"""
BPOSD decoding for qudit distance upper bound finding. 
This is a very simple algorithm, not too optimised.
Uses a prefix/suffix elementwise multiplication scheme for check to variable messages
and FFT for convolutions for variable to check messages. 
over marginal distributions. Note that the paper on non-binary LDPC decoding
uses the FWHT (fast walsh hadamard transform) over GF(2^m), but here we want q prime. 

Then we use OSD with Gauss-Jordan elimination 
"""
import itertools

import numpy as np 
import time

def default_prior(n, q, p):
    """
    Assume a model where P(no error) = 1-p, 
    P(error to any nonzero shift) = p/(q-1).
    This forms our "prior" probability distribution.
    Described in this paper about qudits: 
    https://arxiv.org/pdf/2501.11579
    """
    # create an array of shape (n,q) filled with values p/q-1
    prior = np.full((n,q), p/(q-1))
    # replace the first column with 1-p only
    prior[:, 0] = 1-p
    return prior

class quditBPOSD:
    def __init__(self, q, priors=None, max_iter=50):
        self.q = q
        self.priors = priors
        self.max_iter = max_iter

    def elementwise(msgs):
        # msgs is a d*q array of d probability vectors
        # representing the probability of a bit shift error for each 0 to q-1
        # we want to compute an elementwise product of all probabilities of a column excluding row i
        # a fast way to do this is to keep track of things
        d, q = msgs.shape
        prefix = np.ones((d + 1, q))
        for i in range(d):
            prefix[i + 1] = prefix[i] * msgs[i]
        suffix = np.ones((d + 1, q))
        for i in range(d - 1, -1, -1):
            suffix[i] = suffix[i + 1] * msgs[i]
        out = prefix[:d] * suffix[1:]
        row_sums = out.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return out / row_sums   
        # returns a d*q array where each row is 
        # the elmentwise product of all rows except row i

    
    def convolve(self, msgs, coeffs, paritycheck):
        # NOTE: in https://www.cl.cam.ac.uk/research/dtg/archived/files/publications/public/ic231/40862.pdf
        # this step is done using a Fast-Walsh Hadamard Transform. Here we do it using an FFT instead

        # compute the distribution of the sum of neighbouring variables
        # at a check node
        d, _ = msgs.shape
        q = self.q
        inv = [pow(int(c), -1, q) for c in coeffs]

        # UNDERSTAND THIS BETTER
        # permute each incoming distribution: g_i[k] = msgs[i][ inv[i]*k mod q ]
        idx = (np.outer(inv, np.arange(q)) % q)
        g = np.take_along_axis(msgs, idx.astype(int), axis=1)

        # circular convolution of all-but-one, via FFT prefix/suffix products
        G = np.fft.fft(g, axis=1)
        prefix = np.ones((d + 1, q), dtype=complex)
        for i in range(d):
            prefix[i + 1] = prefix[i] * G[i]
        suffix = np.ones((d + 1, q), dtype=complex)
        for i in range(d - 1, -1, -1):
            suffix[i] = suffix[i + 1] * G[i]
        combined_F = prefix[:d] * suffix[1:]
        h = np.fft.ifft(combined_F, axis=1).real  # (d,q), h[i] = dist of sum_{j!=i} f_j
        h = np.clip(h, 0, None)
        h_sums = h.sum(axis=1, keepdims=True)
        h_sums[h_sums == 0] = 1.0
        h = h / h_sums

        # message to neighbour i: mu[e] = h_i[ (syndrome_bit - coeffs[i]*e) mod q ]
        out = np.zeros((d, q))
        for i in range(d):
            e_vals = np.arange(q)
            idx_i = (paritycheck - coeffs[i] * e_vals) % q
            out[i] = h[i][idx_i]
            s = out[i].sum()
            if s > 0:
                out[i] /= s
        return out    
    
    def bp_decode(self, H, s):
        """
        Belief-Propagation only decode.
        Args: 
            H - the parity check matrix H_x or H_z
            s - the measured syndrome, s_z for H_x, s_x for H_z
        Returns:
            decoding - the output correction 
            marginals - the marginal probability distributions for all 0 to w-1 bitshifs
            converged - did BP succeed in giving the correct error set for the observed syndrome?
        If BP didn't succeed then we need to pass it through OSD. 
        """
        H = np.asarray(H) % self.q
        s = np.asarray(s) % self.q
        m, n = H.shape # PC check matrix dimensions

        check_nbrs = [np.nonzero(H[c])[0] for c in range(m)]
        var_nbrs = [np.nonzero(H[:, v])[0] for v in range(n)]

        # message passed from bit to check 
        # numpy.tile(A, reps)[source]
        # Construct an array by repeating self.priors[v] the number of times given by (len(var_nbrs[v]), 1)
        # Do this for every v from 0 to n
        bit_to_check = [np.tile(self.priors[v], (len(var_nbrs[v]), 1)) for v in range(n)]

        # message passed from check to bit
        # np.full 
        check_to_bit = [np.full((len(check_nbrs[c]), self.q), 1.0 / q) for c in range(m)]


        # TO BE UPDATED:
        decoding = np.zeros(n, dtype=int) # the correction we think so far
        marginals = self.priors.copy() # marginal error probabilities (BP estimates this)
        converged = False # this is False while H e != s (or H @ decoding != s)


        for i in range(self.max_iter):

            # send msgs from check to variable 
            new_check_to_bit = []
            # lets go through each parity check and send messages
            for c in range(m):
                # which bits does the check touch?
                nbrs = check_nbrs[c]
                # get parity check eqation coeffs
                coeffs = H[c, nbrs]

                # gather incoming msgs
                msgs = np.array([
                    bit_to_check[v][np.where(var_nbrs[v] == c)[0][0]] for v in nbrs
                ])

                # bit_to_check stors all msgs leaving variable v
                # as defined in the previous iteration btw

                # now we compute outgoing msgs
                new_check_to_bit.append(self.convolve(msgs, coeffs, q, s[c]))
            check_to_bit = new_check_to_bit

            # get posterior marginals + hard decision
            # lets go through each variable 
            for v in range(n):
                # get neighbouring checks
                nbrs = var_nbrs[v]
                # colect incoming check msgs
                incoming = np.array([
                    check_to_bit[c][np.where(check_nbrs[c] == v)[0][0]]
                    for c in nbrs
                ]) if len(nbrs) else np.zeros((0,self.q))
                post = self.priors[v].copy()
                # multiply through all the msgs
                for row in incoming:
                    post = post*row
                
                # renormalise the probabilites
                normalsum = post.sum()
                if normalsum > 0:
                    post = post / normalsum
                else:
                    # if they sum to 0 I think someting might've gone wrong
                    raise ValueError("Unnormalised probabilities should not sum to 0!")
                marginals[v] = post
                # get out the hard decision - pick the qudit shift value with the highest probability
                decoding[v] = int(np.argmax(post))

            if np.array_equal((H @ decoding) % q, s):
                converged = True
                break 

            # send msgs from variable to check
            for v in range(n):
                nbrs = var_nbrs[v]
                if len(nbrs) == 0:
                    continue
                # incoming msgs:
                incoming = np.array([
                    check_to_bit[c][np.where(check_nbrs[c] == v)[0][0]] for c in nbrs
                ])
                # convolution excluding self each time
                elemented = self.elementwise(incoming)
                out = self.priors[v][None, :] * elemented
                row_sums = out.sum(axis=1, keepdims=True)
                bit_to_check[v] = out / row_sums
            return decoding, marginals, converged 
        
    def MRB(self, H, s, reliability):
        """
        Gauss-Jordan elimination for Most-Reliable-Basis calculation. 
        Args:
            H - the parity check matrix 
            s - the observed syndrome 
            reliability - for a marginal distribution generated by bp_decode, 
            what you should feed into this is marginals.max(axis = 1), i.e. the maximum 
        """
        m,n = H.shape
        M = np.concatenate([H % self.q, (s % self.q).reshape(-1,1)], axis=1).astype(np.int64)
        # sort by -reliability and get the indices of this new order
        order = np.argsort(-reliability, kind="stable")

        used_rows = set()
        pivot_cols = []
        pivot_rows = []

        # process columns in reliability order
        # prefer reliable columns as pivotes in OSD
        for col in order:
            # find every row not already used as a pivot that has a nonzero entry mod q
            # in this column. i.e. rows that that could serve as the pivot row for this column
            candidates = [r for r in range(m) if r not in used_rows and M[r, col] % q != 0]
            # if every unused row is zero in this column, this column can't
            # be a new pivot since it's already been reduces to zero in earlier eliminations
            if not candidates:
                continue
            # pick the first available candidate row. 
            # this is technically arbitrary, could be random instead
            r = candidates[0]
            
            # since q is prime, every nonzero element of Z_q is invertible. 
            # here we compute the modular inverseof the pivot entry M[r, col] and rescale the
            # entire row r so that the pivot entry becomes 1 for Gauss-Jordan elimination
            inv = pow(int(M[r, col]), -1, self.q)
            M[r, :] = (M[r, :] * inv) % q 
            for r2 in range(m):
                if r2 != r and M[r2, col] %q  != 0:
                    M[r2, :] = (M[r2, :] - M[r2, col] * M[r, :]) % self.q 
                    # eliminate this column from every other row 
            used_rows.add(r)
            pivot_cols.append(int(col))
            pivot_rows.append(r)
            if len(pivot_cols) == m:
                break
        return pivot_cols, pivot_rows, M
    
    def sol_from_pivots(n, q, pivot_cols, pivot_rows, M, nonpivot_values = None):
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
    

    def osd_decode(self, H, s, reliability, q, order=0, weight_cost=None):
        H = np.asarray(H) % q
        s = np.asarray(s) % q
        m, n = H.shape

        pivot_cols, pivot_rows, M = self.MRB(H, s, reliability, q)

        best_e = self.sol_from_pivots(n, q, pivot_cols, pivot_rows, M)
        best_cost = np.count_nonzero(best_e)
        # TODO: explain what's going on here
        if order > 0:
            pivot_set = set(pivot_cols)
            order_full = np.argsort(-reliability, kind="stable")
            nonpivot_cols_by_reliability = [c for c in order_full if c not in pivot_set]
            reprocess_cols = nonpivot_cols_by_reliability[:order]

            for combo in itertools.product(range(q), repeat=len(reprocess_cols)):
                if all(v == 0 for v in combo):
                    continue  # that's just OSD-0, already have it
                nonpivot_values = dict(zip(reprocess_cols, combo))
                e = self.sol_from_pivots(n, q, pivot_cols, pivot_rows, M, nonpivot_values)
                cost = np.count_nonzero(e)
                if cost < best_cost:
                    best_cost = cost
                    best_e = e

        return best_e, True
    
    def distance_upper_bound_bposd_qudit(
        self,
        stab,
        logicOp,
        num_trials=200,
        max_iter=30,
        osd_order=0,
        p_search=0.5,
        max_time=None,
        verbose=False,
    ):
        qudit = self.q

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
            stab_coeffs = rng.integers(0, qudit, size=m)
            ell = (logicOp + stab_coeffs @ stab) % qudit

            H_aug = np.vstack([stab, ell])
            s_aug = np.zeros(m + 1, dtype=int)
            s_aug[-1] = 1

            # random per-trial priors: diversifies which low-weight
            # representative BP's message passing tends to settle into.
            p_trial = rng.uniform(max(0.05, p_search - 0.25), min(0.9, p_search + 0.25))
            priors = default_prior(n, qudit, p_trial)

            decoding, marginals, converged = self.bp_decode(H_aug, s_aug, priors, qudit, max_iter=max_iter)

            if converged:
                e = decoding
            else:
                reliability = marginals.max(axis=1)
                e, _ = self.osd_decode(H_aug, s_aug, reliability, qudit, order=osd_order)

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
                
            

                

