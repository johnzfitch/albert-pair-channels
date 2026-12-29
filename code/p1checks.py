"""p1checks.py --- checks for the operator-spectrum and boundary cluster.

Exact parts use fractions.Fraction; the floating-point parts print "regression:".
"""
import random
from fractions import Fraction as F
from albert_exact import *

struct_tensor()
rnd = random.Random(20260811)


def rvV(m=3):
    return PiV(vec(rnd.randint(-m, m), rnd.randint(-m, m), rnd.randint(-m, m),
                   tuple(F(rnd.randint(-m, m)) for _ in range(8)),
                   tuple(F(rnd.randint(-m, m)) for _ in range(8)),
                   tuple(F(rnd.randint(-m, m)) for _ in range(8))))


def PiV_matrix():
    M = eye()
    for i in range(27):
        for j in range(3):
            M[i][j] -= F(1, 3) if i < 3 else F(0)
    return M


def report(name, ok):
    print(("PASS " if ok else "FAIL ") + name)


def exact_block():
    PV = PiV_matrix()
    okA = okB = okC = okD = True
    for _ in range(3):
        x = rvV()
        Lx = L(x)
        L3 = matmat(matmat(Lx, Lx), Lx)
        Mx = matmat(PV, Lx)
        M3 = matmat(matmat(Mx, Mx), Mx)
        okA &= (mtrace(Lx) == 9 * tr(x))
        okB &= (mtrace(L3) == 0)
        okC &= (-mtrace(M3) / 3 == norm_cubic(x))
        okD &= (determinant(P(x)) == norm_cubic(x) ** 18)
    report("tr_J L_x = 9 tr x", okA)
    report("tr_J L_x^3 = 0 on V", okB)
    report("N(x) = -(1/3) tr_V M_x^3", okC)
    report("det_R P(x) = N(x)^18", okD)
    # The boundary Peirce block sizes 10 | 16 | 1 of prop:boundaryspec are computed
    # from the spectrum of P(q^{1/2}) in p1checks_gaps.py; det_R P(q^{1/2})/N(q)^9 is
    # evaluated in numeric_block below.


def numeric_block():
    try:
        import numpy as np
        from scipy.linalg import expm, logm
        import albert_num as A
    except Exception as exc:                                   # pragma: no cover
        print("SKIP numeric block:", exc)
        return
    rng = np.random.default_rng(20260811)
    Gh = np.diag(np.sqrt(A.G))
    Gi = np.diag(1.0 / np.sqrt(A.G))

    mx = 0
    for _ in range(200):
        U = A.polar(A.rand_pos(rng, 3., 2.), A.rand_pos(rng, 3., 2.))[1]
        Vv = A.polar(A.rand_pos(rng, 3., 2.), A.rand_pos(rng, 3., 2.))[1]
        sv = np.linalg.svd(Gh @ (U - Vv) @ Gi, compute_uv=False)
        mx = max(mx, int((sv > 1e-9).sum()))
    print("regression: max rank(U-V) over 200 F_4 pairs =", mx, "(ceiling 24)")

    c = [np.zeros(27) for _ in range(3)]
    for i in range(3):
        c[i][i] = 1.0
    kap = np.array([2.3, 0.7, 1.4])
    edges = {(1, 2): slice(3, 11), (2, 0): slice(11, 19), (0, 1): slice(19, 27)}

    def Dmap(h):
        D = np.zeros((27, 27))
        for (i, j), sl in edges.items():
            hij = np.zeros(27)
            hij[sl] = h[sl]
            a = 0.5 * np.tanh((np.log(kap[i]) - np.log(kap[j])) / 4)
            z = a * hij
            D += 4 * (A.L(z) @ A.L(c[i]) - A.L(c[i]) @ A.L(z))
        return D

    B = []
    for k in range(3, 27):
        v = np.zeros(27)
        v[k] = 1.0
        v /= np.sqrt(A.tf(v, v))
        B.append(v)
    M = np.array([(Gh @ Dmap(v) @ Gi).ravel() for v in B]).T
    sv = np.linalg.svd(M, compute_uv=False)
    pred = 3.0 ** 12 * np.prod([abs(np.tanh((np.log(kap[i]) - np.log(kap[j])) / 4)) ** 8
                                for i, j in ((0, 1), (0, 2), (1, 2))])
    print("regression: nonzero singular values =", int((sv > 1e-9).sum()),
          " 24-volume / (3^12 prod|tanh|^8) = %.6f" % (np.prod(sv) / pred))

    n = 5
    def sym():
        Mm = rng.standard_normal((n, n))
        return (Mm + Mm.T) / 2
    X, Y = sym(), sym()
    C = X @ Y - Y @ X
    br = lambda a, b: a @ b - b @ a
    Q4 = -(br(X, br(X, C)) + 3 * br(Y, br(X, C)) + br(Y, br(Y, C))) / 24.0
    print("regression: quartic compact term, residual ratios")
    for eps in (0.08, 0.04, 0.02, 0.01):
        Aeps = expm(eps * X) @ expm(eps * Y)
        H = np.real(expm(0.5 * logm(Aeps @ Aeps.T)))
        Kl = np.real(logm(np.linalg.solve(H, Aeps)))
        print("   eps=%.3f  ||K-e^2C/2||/e^4=%.4f   ||K-e^2C/2-e^4Q4||/e^6=%.4f"
              % (eps, np.linalg.norm(Kl - eps ** 2 * C / 2) / eps ** 4,
                 np.linalg.norm(Kl - eps ** 2 * C / 2 - eps ** 4 * Q4) / eps ** 6))

    for eps in (1e-2, 1e-4):
        q = np.array([1.0, 1.3, eps] + [0.0] * 24)
        Mm = Gh @ A.P(A.sqrt_J(q)) @ Gi
        ev = np.sort(np.abs(np.linalg.eigvals(Mm)))[::-1]
        print("regression: eps=%g  cond*eps=%.6f  det/N^9=%.10f"
              % (eps, ev[0] / ev[-1] * eps,
                 np.linalg.det(Mm) / A.detJ(q) ** 9))





def character_block():
    """Symbolic certificates in the SU(3) character variables."""
    try:
        import sympy as sp
    except Exception as exc:                                   # pragma: no cover
        print("SKIP character block:", exc); return
    z1, z2 = sp.symbols('z1 z2')
    Z = [z1, z2, 1 / (z1 * z2)]
    x = sp.simplify(sum(Z)); y = sp.simplify(sum(1 / z for z in Z))
    ev = [sp.Integer(1)] * 3
    for k in range(3):
        ev += [Z[k]] * 3 + [1 / Z[k]] * 3
    ev += [Z[i] / Z[j] for i in range(3) for j in range(3) if i != j]
    D = sp.simplify(x**2 * y**2 - 4 * x**3 - 4 * y**3 + 18 * x * y - 27)
    ok1 = sp.simplify(sp.together(sp.prod([1 + e for e in ev])
                                  - 8 * (2 + x + y)**6 * (x * y - 1)**2)) == 0
    nz = [e - 1 for e in ev if sp.simplify(e - 1) != 0]
    ok2 = sp.simplify(sp.together(sp.prod(nz) - (x - y)**6 * D)) == 0
    T1 = sp.simplify(sum(ev)); T2 = sp.simplify(sum(e**2 for e in ev))
    ok3 = sp.simplify(sp.together(T2 - (T1**2 - 2 * T1
                                        - 2 * (x + y)**2 * ((x + y) + 3)))) == 0
    s_, r_ = x + y, x * y
    ok4 = sp.simplify(sp.expand((x - y)**6 * D
                                - (4 * r_ - s_**2)**3
                                * (27 - 18 * r_ + 4 * s_**3
                                   - 12 * s_ * r_ - r_**2))) == 0
    for nm, ok in (("det(I+U) = 8(2+x+y)^6(xy-1)^2", ok1),
                   ("e_24(U-I) = (x-y)^6 Delta(x,y)", ok2),
                   ("T_2 = T_1^2 - 2T_1 - 2s^2(s+3)", ok3),
                   ("e_24 in (s,r) form", ok4)):
        print(("PASS " if ok else "FAIL ") + nm)


def rank_block():
    """Differential ranks of the combined observables."""
    try:
        import numpy as np, albert_num as A
    except Exception as exc:                                   # pragma: no cover
        print("SKIP rank block:", exc); return
    rng = np.random.default_rng(20260810)
    adj = lambda v: A.jo(v, v) - A.tr(v) * v + ((A.tr(v)**2 - A.tf(v, v)) / 2) * A.E
    cross = lambda a, b: adj(a + b) - adj(a) - adj(b)
    dN = lambda a, b, c: A.tf(cross(a, b), c) / 6
    s3 = lambda v: [A.tr(v), (A.tr(v)**2 - A.tf(v, v)) / 2, A.detJ(v)]
    def inv10(q, K):
        return np.array(s3(q) + s3(K) + [A.tf(q, K), dN(q, q, K), dN(q, K, K),
                                         A.tf(adj(q), adj(K))])
    def resid(q, K):
        return A.PiV(0.5 * (A.P(A.sqrt_J(q)) @ K + A.P(A.sqrt_J(K)) @ q)
                     - q - K + A.E)
    def feat(q, K, withx):
        U = A.polar(q, K)[1]
        p = [inv10(q, K), U.ravel()]
        if withx:
            p.append(resid(q, K))
        return np.concatenate(p)
    h = 1e-4
    for withx in (False, True):
        q = A.rand_pos(rng, 3., 0.8); K = A.rand_pos(rng, 3., 0.8)
        C = []
        for side in (0, 1):
            for k in range(27):
                e = np.zeros(27); e[k] = h
                a = (q + e, K) if side == 0 else (q, K + e)
                b = (q - e, K) if side == 0 else (q, K - e)
                C.append((feat(*a, withx) - feat(*b, withx)) / (2 * h))
        sv = np.linalg.svd(np.array(C).T, compute_uv=False)
        r = int((sv > 1e-7 * sv[0]).sum())
        print("regression: rank d(I_10,U%s) = %d  (expected %d)"
              % (", x" if withx else "", r, 54 if withx else 52))


if __name__ == "__main__":
    exact_block()
    character_block()
    rank_block()
    numeric_block()
