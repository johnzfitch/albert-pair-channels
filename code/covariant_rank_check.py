"""covariant_rank_check.py --- the dimensions behind rem:covrank.

For F4 on V+V, cofree (Schwarz 1978/79), the module of polynomial covariants
V+V -> W is free over the invariant ring of rank dim W^H, H the generic pair
stabilizer.  This script computes dim End(V)^H and dim str(J)^H at three random
generic pairs, with H given by its Lie algebra h (the 8-dimensional joint
annihilator of the pair in f4), each with its singular-value gap at relative
threshold 1e-8.  Predicted: 82 and 17.
Run from this directory:  python covariant_rank_check.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import albert_num as A  # noqa: E402

DIM = 27
rng = np.random.default_rng(7)
Ls = [A.L(np.eye(DIM)[i]) for i in range(DIM)]
mats = [Ls[i] @ Ls[j] - Ls[j] @ Ls[i] for i, j in itertools.combinations(range(DIM), 2)]
_, s, vt = np.linalg.svd(np.array([m.ravel() for m in mats]), full_matrices=False)
r = int(np.sum(s > 1e-9 * s[0]))
DER = [vt[k].reshape(DIM, DIM) for k in range(r)]

# orthonormal (trace-form) basis of V as columns, and its dual for restriction
G = np.diag(A.G)
E = A.E
Pv = np.eye(DIM) - np.outer(E, E @ G) / 3.0        # projector onto V along e
_, _, vt2 = np.linalg.svd(Pv)
Vb = np.linalg.qr(Pv @ rng.standard_normal((DIM, 26)))[0]   # 26 columns spanning V
Vpinv = np.linalg.pinv(Vb)


def null_dim(M, tol=1e-8):
    sv = np.linalg.svd(M, compute_uv=False)
    k = int(np.sum(sv > tol * sv[0]))
    return M.shape[1] - k, (sv[k - 1] / sv[k] if k < len(sv) and sv[k] > 0 else np.inf)


for trial in range(3):
    q = A.rand_pos(rng, 3.0, 1.0)
    K = A.rand_pos(rng, 3.0, 1.0)
    M = np.array([np.concatenate([D @ q, D @ K]) for D in DER]).T
    _, sv, vt3 = np.linalg.svd(M)
    k = int(np.sum(sv > 1e-8 * sv[0]))
    h = [sum(c * D for c, D in zip(row, DER)) for row in vt3[k:]]
    # End(V)^h : X (26x26) with [D|_V, X] = 0 for all D in h
    rows = []
    for D in h:
        Dv = Vpinv @ D @ Vb
        rows.append(np.kron(Dv, np.eye(26)) - np.kron(np.eye(26), Dv.T))
    endV, g1 = null_dim(np.vstack(rows))
    # str(J)^h : str(J) = span{L_x} + Der, 79-dim; elements Z with [D, Z] = 0
    strb = [Ls[i] for i in range(DIM)] + DER
    Sb = np.array([Z.ravel() for Z in strb]).T            # 729 x 79
    rows2 = []
    for D in h:
        rows2.append(np.array([(D @ Z - Z @ D).ravel() for Z in strb]).T)
    strH, g2 = null_dim(np.vstack(rows2))
    print(f"trial {trial}: dim h = {len(h)}; dim End(V)^h = {endV} (gap {g1:.1e}); "
          f"dim str(J)^h = {strH} (gap {g2:.1e})")
