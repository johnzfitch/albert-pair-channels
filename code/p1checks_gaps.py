"""p1checks_gaps.py --- what p1checks.py reports without computing.

p1checks.py prints the boundary Peirce block sizes 10 | 16 | 1 from a typed-in
list, and prints the ranks of the 200-pair experiment (cor:rank24) and of
rem:residuerecovers without a singular-value gap, the first at an absolute
threshold. This script recomputes those three items on the same seeded draws:
  1. the spectrum of P(q^{1/2}) for q = diag(1, 1.3, eps), clustered by size;
  2. rank(U - V) over the same 200 pairs at relative threshold 1e-9, with the
     smallest gap sigma_r / sigma_{r+1};
  3. the two differential ranks of rem:residuerecovers at relative threshold
     1e-7, with their gaps.
Run from this directory:  python p1checks_gaps.py
"""
import numpy as np
import albert_num as A

Gh = np.diag(np.sqrt(A.G))
Gi = np.diag(1.0 / np.sqrt(A.G))

# general position: the F_4 stabilizer of a pair has dimension 8 (orbit dimension 44)
import itertools as _it
_Ls = [A.L(np.eye(27)[i]) for i in range(27)]
_mats = [_Ls[i] @ _Ls[j] - _Ls[j] @ _Ls[i] for i, j in _it.combinations(range(27), 2)]
_, _sd, _vtd = np.linalg.svd(np.array([m.ravel() for m in _mats]), full_matrices=False)
_DER = [_vtd[k].reshape(27, 27) for k in range(int(np.sum(_sd > 1e-9 * _sd[0])))]


def stab_dim(q, K, tol=1e-8):
    """Dimension of the joint annihilator of (q, K) in Der(J), with its gap."""
    M = np.array([np.concatenate([D @ q, D @ K]) for D in _DER]).T
    sv = np.linalg.svd(M, compute_uv=False)
    r = int(np.sum(sv > tol * sv[0]))
    return len(_DER) - r, (sv[r - 1] / sv[r] if r < len(sv) else np.inf)

# 1. boundary spectrum
for eps in (1e-2, 1e-4):
    q = np.array([1.0, 1.3, eps] + [0.0] * 24)
    ev = np.sort(np.abs(np.linalg.eigvals(Gh @ A.P(A.sqrt_J(q)) @ Gi)))[::-1]
    # P(q^{1/2}) has eigenvalue sqrt(l_a l_b) on J_ab and l_a on R e_a; the blocks
    # by Peirce space of e_3 are J_0(e_3) = R e_1 + R e_2 + J_12 (eigenvalues
    # free of eps), J_1/2(e_3) = J_13 + J_23 (eigenvalues ~ sqrt(eps)) and
    # J_1(e_3) = R e_3 (eigenvalue eps)
    big = int(np.sum(ev > 0.5))
    mid = int(np.sum((ev <= 0.5) & (ev > 3 * eps)))
    small = int(np.sum(ev <= 3 * eps))
    print("boundary eps=%g: Peirce block sizes %d | %d | %d" % (eps, big, mid, small))

# 2. rank(U - V) over 200 pairs, same draws as p1checks.numeric_block
rng = np.random.default_rng(20260811)
ranks, gaps, gp = [], [], []
for _ in range(200):
    q1, K1, q2, K2 = (A.rand_pos(rng, 3., 2.) for _ in range(4))
    gp += [stab_dim(q1, K1)[0], stab_dim(q2, K2)[0]]
    U = A.polar(q1, K1)[1]
    Vv = A.polar(q2, K2)[1]
    sv = np.linalg.svd(Gh @ (U - Vv) @ Gi, compute_uv=False)
    r = int(np.sum(sv > 1e-9 * sv[0]))
    ranks.append(r)
    if r < len(sv):
        gaps.append(sv[r - 1] / max(sv[r], 1e-300))
print("cor:rank24: ranks over 200 pairs %s, relative threshold 1e-9, smallest gap 10^%.1f"
      % (sorted(set(ranks)), np.log10(min(gaps))))
print("general position of the 400 pairs behind those transports: stabilizer dimensions %s"
      % {d: gp.count(d) for d in sorted(set(gp))})

# 3. rem:residuerecovers, same construction and seed as p1checks.rank_block
rng = np.random.default_rng(20260810)
adj = lambda v: A.jo(v, v) - A.tr(v) * v + ((A.tr(v) ** 2 - A.tf(v, v)) / 2) * A.E
cross = lambda a, b: adj(a + b) - adj(a) - adj(b)
dN = lambda a, b, c: A.tf(cross(a, b), c) / 6
s3 = lambda v: [A.tr(v), (A.tr(v) ** 2 - A.tf(v, v)) / 2, A.detJ(v)]


def inv10(q, K):
    return np.array(s3(q) + s3(K) + [A.tf(q, K), dN(q, q, K), dN(q, K, K),
                                     A.tf(adj(q), adj(K))])


def resid(q, K):
    return A.PiV(0.5 * (A.P(A.sqrt_J(q)) @ K + A.P(A.sqrt_J(K)) @ q) - q - K + A.E)


def feat(q, K, withx):
    U = A.polar(q, K)[1]
    p = [inv10(q, K), U.ravel()]
    if withx:
        p.append(resid(q, K))
    return np.concatenate(p)


h = 1e-4
for withx in (False, True):
    q = A.rand_pos(rng, 3., 0.8)
    K = A.rand_pos(rng, 3., 0.8)
    print("rem:residuerecovers pair: stabilizer dimension %d (gap 10^%.1f)"
          % (stab_dim(q, K)[0], np.log10(stab_dim(q, K)[1])))
    C = []
    for side in (0, 1):
        for k in range(27):
            e = np.zeros(27)
            e[k] = h
            a = (q + e, K) if side == 0 else (q, K + e)
            b = (q - e, K) if side == 0 else (q, K - e)
            C.append((feat(*a, withx) - feat(*b, withx)) / (2 * h))
    sv = np.linalg.svd(np.array(C).T, compute_uv=False)
    r = int((sv > 1e-7 * sv[0]).sum())
    if r < len(sv):
        gap = "gap 10^%.1f" % np.log10(sv[r - 1] / sv[r])
    else:
        gap = "full rank (%d input coordinates), no gap; sigma_min/sigma_max = %.1e" % (
            len(sv), sv[-1] / sv[0])
    print("rem:residuerecovers: rank d(I_10,U%s) = %d, relative threshold 1e-7, %s"
          % (", x" if withx else "", r, gap))
