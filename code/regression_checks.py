"""regression_checks.py --- regression checks for thm:stratum, thm:h3c, rem:h3cuse,
prop:basepoint and cor:attained / rem:attainedsmall.

Copy for "Pair channels, polar transport, and the generic compact stratum on the
Albert algebra".  It is the script of the unified manuscript (r13) with check 4
(role-complete star flatness, a statement of the companion gauge note) removed;
the numbering of the remaining checks is kept, and check 4 drew from the shared
generator after every other random draw, so checks 1, 2, 3, 5 and 6 print what
they printed before.

Run from this directory:  python regression_checks.py
Uses albert_num.py / albert_exact.py (the paper's double-precision and exact
H_3(O), packed coordinates (a1,a2,a3,a,b,c), Gram diag(1,1,1,2 I_24)).

Checks, in order:
  1. thm:stratum witness: u = diag(1,0,-1), v zero-diagonal Hermitian with
     v12 = v23 = 1, v31 = i, embedded in H_3(C) = Hermitian matrices over
     C = span(1, e1) in O.  Characteristic polynomial of -i[u,v]; F4 stabilizer
     dimension of (q_eps, K_eps); multiplicity pattern of U on J; angles of the
     unitary polar factor W_eps against eps^2 lambda / 8; det(I+U) and e24(U-I).
  2. thm:h3c at random generic pairs: B = Fix(H) is a 9-dim Jordan subalgebra
     containing e, q, K, Peirce dims (2,2,2), dim Der(B) = 8, U(B) = B.
  3. rem:h3cuse: det[u,v] = 2i (u1-u2)(u2-u3)(u3-u1) Im(v12 v23 v31).
  4. (removed in this copy; see above)
  5. thm:basepoint residual and the hol-vs-U separation (two norms).
  6. cor:attained: singular values of the class map and of the
     (tr U, tr U^2) Jacobian at the witness.
Every rank is reported with its threshold and the singular-value gap at the cut.

Note: the printed e24 values are products of 24 small numbers; at eps <= 0.1
the polynomial form (x-y)^6 Delta loses all precision in double arithmetic and
the two printed forms disagree. The proof uses the trigonometric form
analytically and does not rely on these numbers.
"""
import itertools
import os
import sys

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import albert_num as A  # noqa: E402

DIM = 27
rng = np.random.default_rng(20261013)


def embed_herm(M):
    x = np.zeros(DIM)
    x[0], x[1], x[2] = M[0, 0].real, M[1, 1].real, M[2, 2].real
    for off, z in ((3, M[1, 2]), (11, M[2, 0]), (19, M[0, 1])):
        x[off], x[off + 1] = z.real, z.imag
    return x


def rank_gap(M, tol):
    s = np.linalg.svd(M, compute_uv=False)
    r = int(np.sum(s > tol * s[0]))
    gap = s[r - 1] / s[r] if r < len(s) and s[r] > 0 else np.inf
    return r, s, gap


def der_basis():
    Ls = [A.L(np.eye(DIM)[i]) for i in range(DIM)]
    mats = [Ls[i] @ Ls[j] - Ls[j] @ Ls[i] for i, j in itertools.combinations(range(DIM), 2)]
    M = np.array([m.ravel() for m in mats])
    _, s, vt = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(s > 1e-9 * s[0]))
    return [vt[k].reshape(DIM, DIM) for k in range(r)], s[r - 1] / s[r]


DER, g = der_basis()
print(f"dim Der(J) = {len(DER)}  (gap {g:.1e})")


def stab(points):
    M = np.array([np.concatenate([D @ p for p in points]) for D in DER]).T
    _, s, vt = np.linalg.svd(M)
    r = int(np.sum(s > 1e-8 * s[0]))
    gap = s[r - 1] / s[r] if r < len(s) else np.inf
    return [sum(c * D for c, D in zip(row, DER)) for row in vt[r:]], gap


def polar_W(eps, u, v):
    M = expm(eps * u / 2) @ expm(eps * v / 2)
    Uw, sv, Vh = np.linalg.svd(M)
    S_half = Uw @ np.diag(sv) @ Uw.conj().T
    return np.linalg.solve(S_half, M)


u = np.diag([1.0, 0.0, -1.0]).astype(complex)
v = np.zeros((3, 3), complex)
v[0, 1], v[1, 2], v[2, 0] = 1, 1, 1j
v = v + v.conj().T

print("\n== 1. witness ==")
H = -1j * (u @ v - v @ u)
lam = np.sort(np.linalg.eigvalsh(H))
print("char poly of -i[u,v]:", np.round(np.poly(H).real, 12), " eigenvalues", lam)
try:
    import sympy as sp
    lam_s = sp.Symbol("lambda")
    us = sp.diag(1, 0, -1)
    vs = sp.Matrix([[0, 1, -sp.I], [1, 0, 1], [sp.I, 1, 0]])   # v12 = v23 = 1, v31 = i, Hermitian
    Hs = sp.expand(-sp.I * (us * vs - vs * us))
    cp = sp.expand(Hs.charpoly(lam_s).as_expr())
    print("exact (sympy, Gaussian-integer entries): char poly of -i[u,v] =", cp,
          "   equals lambda^3 - 6 lambda - 4:", sp.simplify(cp - (lam_s**3 - 6*lam_s - 4)) == 0)
except ImportError as exc:  # pragma: no cover
    print("SKIP exact characteristic polynomial:", exc)
agree_max = 0.0
for eps in (0.4, 0.2, 0.1, 0.05):
    q, K = embed_herm(expm(eps * u)), embed_herm(expm(eps * v))
    _, U, _ = A.polar(q, K)
    st, sgap = stab([q, K])
    ev = np.linalg.eigvals(U)
    ang = np.angle(ev)
    pos = np.sort(ang[ang > 1e-9])
    groups = []
    for a in pos:
        if groups and abs(a - groups[-1][0]) < 1e-7:
            groups[-1].append(a)
        else:
            groups.append([a])
    n0 = int(np.sum(np.abs(ang) < 1e-9))
    th = np.sort(np.angle(np.linalg.eigvals(polar_W(eps, u, v))))
    pred = np.sort(eps ** 2 * lam / 8)
    mult6 = sorted(round(gp[0], 9) for gp in groups if len(gp) == 3)
    print(f"eps={eps}: dim stab={len(st)} (gap {sgap:.1e}); #angle 0 = {n0}; "
          f"complex multiplicities {sorted(len(gp) for gp in groups)}")
    print(f"   multiplicity-6 |angles| of U {mult6}")
    print(f"   |angles| of W              {sorted(round(abs(t), 9) for t in th)}")
    agree = max(abs(a - b) for a, b in zip(sorted(gp[0] for gp in groups if len(gp) == 3),
                                           sorted(abs(t) for t in th)))
    agree_max = max(agree_max, agree)
    print(f"   max |multiplicity-6 angle of U - |angle of W|| = {agree:.1e}")
    print(f"   (theta - eps^2 lam/8)/eps^4 = {np.round((th - pred) / eps**4, 4)}")
    print(f"   det(I+U) = {np.prod(1 + ev).real:.6e}   (2^27 = {2.0**27:.6e})")
    z = np.exp(1j * th)
    x = z.sum(); y = (1 / z).sum()
    Dl = x**2 * y**2 - 4 * x**3 - 4 * y**3 + 18 * x * y - 27
    print(f"   e24 from chartest (x-y)^6 Delta = {((x - y)**6 * Dl).real:.3e}  "
          f"(2^24 prod sin^6 prod sin^2 = "
          f"{(2**24 * np.prod(np.sin(th / 2))**6 * np.prod([np.sin((th[i]-th[j])/2) for i,j in ((0,1),(0,2),(1,2))])**2):.3e})")

print(f"max over eps of the angle disagreement: {agree_max:.1e}")

print("\n== 2. H3(C) reduction at random generic pairs ==")
for trial in range(3):
    q = A.rand_pos(rng, 3.0, 1.0)
    K = A.rand_pos(rng, 3.0, 1.0)
    st, sgap = stab([q, K])
    M = np.vstack(st)
    _, s, vt = np.linalg.svd(M)
    r = int(np.sum(s > 1e-8 * s[0]))
    Bm = vt[r:].T
    bgap = s[r - 1] / s[r] if r < len(s) else np.inf
    PB = Bm @ np.linalg.pinv(Bm)
    clo = max(np.linalg.norm(A.jo(Bm[:, i], Bm[:, j]) - PB @ A.jo(Bm[:, i], Bm[:, j]))
              for i in range(Bm.shape[1]) for j in range(Bm.shape[1]))
    cont = max(np.linalg.norm(w - PB @ w) for w in (A.E, q, K))
    _, idem = A.idempotents(q)
    Lc = [A.L(c) for c in idem]
    peirce = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        Mij = np.vstack([(Lc[i] - 0.5 * np.eye(DIM)) @ Bm, (Lc[j] - 0.5 * np.eye(DIM)) @ Bm])
        sv = np.linalg.svd(Mij, compute_uv=False)
        peirce.append(int(np.sum(sv < 1e-8 * sv[0])) + max(0, Bm.shape[1] - len(sv)))
    n = Bm.shape[1]
    Bi = np.linalg.pinv(Bm)
    prod = np.array([[Bi @ A.jo(Bm[:, i], Bm[:, j]) for j in range(n)] for i in range(n)])
    rows = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                rr = np.zeros((n, n))
                rr[k, :] += prod[i, j]
                rr[:, i] -= prod[:, j, k]
                rr[:, j] -= prod[i, :, k]
                rows.append(rr.ravel())
    sv = np.linalg.svd(np.array(rows), compute_uv=False)
    dder = int(np.sum(sv < 1e-8 * sv[0]))
    dgap = sv[n * n - dder - 1] / sv[n * n - dder]
    _, U, _ = A.polar(q, K)
    pres = np.linalg.norm(U @ Bm - PB @ U @ Bm)
    print(f"trial {trial}: dim stab={len(st)} (gap {sgap:.1e}), dim B={n} (gap {bgap:.1e}), "
          f"closure {clo:.1e}, contains e,q,K {cont:.1e}, Peirce {peirce}, "
          f"dim Der B={dder} (gap {dgap:.1e}), |U B - B| {pres:.1e}")

print("\n== 3. det[u,v] formula ==")
worst = 0
for _ in range(3):
    uu = np.diag(rng.standard_normal(3)).astype(complex)
    X = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    vv = X + X.conj().T
    vv -= np.diag(np.diag(vv))
    a = np.diag(uu).real
    lhs = np.linalg.det(uu @ vv - vv @ uu)
    rhs = 2j * (a[0] - a[1]) * (a[1] - a[2]) * (a[2] - a[0]) * (vv[0, 1] * vv[1, 2] * vv[2, 0]).imag
    worst = max(worst, abs(lhs - rhs) / abs(rhs))
print(f"max relative residual over 3 draws: {worst:.1e}")

print("\n== 5. basepoint ==")
q = embed_herm(np.diag([1.0, 3, 5]).astype(complex))
k = embed_herm(np.array([[4, 1, 1], [1, 2, .5], [1, .5, 3]], complex))
c = A.P(A.invsqrt_J(q)) @ k
hol = A.P(A.invsqrt_J(k)) @ A.P(A.sqrt_J(q)) @ A.P(A.sqrt_J(c))
_, U1, _ = A.polar(q, c)
_, U0, _ = A.polar(q, k)
idx = [0, 1, 2, 3, 11, 19]
Dd = hol - U0
Gh = np.diag(np.sqrt(A.G[idx]))
print(f"displaced identity residual {A.frob(hol - U1):.1e}")
print(f"||hol - U(q,k)||: trace-form norm on H3(R) block "
      f"{np.linalg.norm(Gh @ Dd[np.ix_(idx, idx)] @ np.linalg.inv(Gh)):.4e}; on all of J {A.frob(Dd):.4e}")

print("\n== 6. class-map rank at the witness ==")


def build(p):
    vv = np.zeros((3, 3), complex)
    vv[0, 1], vv[1, 2], vv[2, 0] = p[0] + 1j * p[1], p[2] + 1j * p[3], p[4] + 1j * p[5]
    return vv + vv.conj().T


def w_angles(p, eps):
    return np.sort(np.angle(np.linalg.eigvals(polar_W(eps, u, build(p)))))[:2]


def traces(p, eps):
    _, U, _ = A.polar(embed_herm(expm(eps * u)), embed_herm(expm(eps * build(p))))
    return np.array([np.trace(U).real, np.trace(U @ U).real])


p0 = np.array([1, 0, 1, 0, 0, 1.0])
for eps, h in ((0.2, 1e-6), (1.0, 1e-5), (1.5, 1e-5)):
    for f, name in ((w_angles, "class map (t1,t2)"), (traces, "(tr U, tr U^2)")):
        J = np.array([(f(p0 + h * np.eye(6)[kk], eps) - f(p0 - h * np.eye(6)[kk], eps)) / (2 * h)
                      for kk in range(6)]).T
        print(f"eps={eps}: {name:18s} singular values {np.linalg.svd(J, compute_uv=False)}")
