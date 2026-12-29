"""effects_check.py --- the regression row of prop:effects (one automorphism carries
the whole normalized effect family).

Run from this directory:  python effects_check.py   (saved run: effects_check_output.txt)

This is the prop:effects section of block_rows.py from the unified manuscript (r13),
extracted verbatim together with the helper functions it calls, so that this paper's
packet does not have to run the attention-block rows of that script.  The section
re-seeds numpy.random.default_rng(20260809) (the master seed) before drawing, exactly
as it did there, so it prints the same numbers.

Checked, for 5 receivers q with 5 sources k_j each (all rand_pos(eta=3, sigma=1)):
  E_j = U(q, K) Ehat_j    with K = sum_j k_j, E_j = P(S^{-1/2}) P(q^{1/2}) k_j,
                          Ehat_j = P(K^{-1/2}) k_j;
  sum_j E_j = e;
  sum_j a_j E_j = P(S^{-1/2}) P(q^{1/2}) M with M = sum_j a_j k_j (central payloads).
Norms of elements are trace-form norms.  Spectral functions f(x) are computed as
f(L_x) e, as in block_rows.py.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import albert_num as A  # noqa: E402

SEED = 20260809
E = A.E.copy()
Gh = np.diag(np.sqrt(A.G))
Gi = np.diag(1.0 / np.sqrt(A.G))


def on(Xm):
    """Operator in trace-form orthonormal coordinates."""
    return Gh @ Xm @ Gi


def nrm(x):
    return float(np.sqrt(max(A.tf(x, x), 0.0)))


def fJ(x, f):
    Lh = on(A.L(x))
    Lh = 0.5 * (Lh + Lh.T)
    w, Qm = np.linalg.eigh(Lh)
    return Gi @ (Qm @ np.diag(f(w)) @ Qm.T) @ Gh @ E


def sqrtJ(x):
    return fJ(x, np.sqrt)


def isqrtJ(x):
    return fJ(x, lambda t: 1.0 / np.sqrt(t))


def P(x):
    return A.P(x)


def polarU(q, K):
    rq = sqrtJ(q)
    S = P(rq) @ K
    return S, P(isqrtJ(S)) @ P(rq) @ P(sqrtJ(K))


print("\n== prop:effects ==")
rng = np.random.default_rng(SEED)
r1 = r2 = r3 = 0.0
for _ in range(5):
    q = A.rand_pos(rng, 3.0, 1.0)
    ks = [A.rand_pos(rng, 3.0, 1.0) for _ in range(5)]
    K = sum(ks)
    Pq = P(sqrtJ(q))
    Aj = [Pq @ k for k in ks]
    S = sum(Aj)
    PSm = P(isqrtJ(S))
    Ej = [PSm @ a for a in Aj]
    Eh = [P(isqrtJ(K)) @ k for k in ks]
    _, U = polarU(q, K)
    r1 = max(r1, max(nrm(e_ - U @ h) / nrm(e_) for e_, h in zip(Ej, Eh)))
    r2 = max(r2, nrm(sum(Ej) - E) / nrm(E))
    aj = rng.standard_normal(5)
    Mm = sum(a_ * k for a_, k in zip(aj, ks))
    out = sum(a_ * e_ for a_, e_ in zip(aj, Ej))
    r3 = max(r3, nrm(out - PSm @ Pq @ Mm) / nrm(out))
print("prop:effects  5 receivers x 5 sources, rand_pos(3,1): max ||E_j - U Ehat_j||/||E_j|| = %.1e; "
      "max ||sum E_j - e||/||e|| = %.1e; moment output max rel = %.1e" % (r1, r2, r3))
