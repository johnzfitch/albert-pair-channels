"""Exact battery: Schur constants, the five value returns, the bridge constants."""
from fractions import Fraction as F
import random
from albert_exact import *

random.seed(20260809)
struct_tensor()

RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + ("   " + detail if detail else ""))
    return ok


def rv(m=2):
    return vec(random.randint(-m, m), random.randint(-m, m), random.randint(-m, m),
               tuple(F(random.randint(-m, m)) for _ in range(8)),
               tuple(F(random.randint(-m, m)) for _ in range(8)),
               tuple(F(random.randint(-m, m)) for _ in range(8)))


def rvV(m=2):
    return PiV(rv(m))


# ---- the inverse metric on V, as an exact rational bivector -----------------
# sum_a b_a (x) b_a  =  sum_k E_k (x) E_k^vee  -  (e (x) e)/3

def sumV(f):
    """sum over an orthonormal basis of V of the bilinear f(b_a, b_a)."""
    tot = None
    for k in range(DIM):
        t = f(basis(k), dual(basis(k)))
        tot = t if tot is None else _acc(tot, t)
    t = f(E, E)
    return _acc(tot, _neg3(t))


def _acc(a, b):
    if isinstance(a, list):
        if isinstance(a[0], list):
            return matadd(a, b)
        return add(a, b)
    return a + b


def _neg3(t):
    if isinstance(t, list):
        if isinstance(t[0], list):
            return matscale(F(-1, 3), t)
        return scale(F(-1, 3), t)
    return -t / 3


# --------------------------------------------------------------- derivations

def D_of(u, v):
    return bracket(L(u), L(v))


def check_derivation(D, n=3):
    for _ in range(n):
        p, q = rv(), rv()
        lhs = matvec(D, jordan_fast(p, q))
        rhs = add(jordan_fast(matvec(D, p), q), jordan_fast(p, matvec(D, q)))
        if lhs != rhs:
            return False
    return True


def main():
    u, v, w0 = rvV(), rvV(), rvV()

    # 1. the multiplication trace
    x, y = rv(), rv()
    report("tr_J(L_x L_y) = 3<x,y> + 2 tr x tr y",
           mtrace(matmat(L(x), L(y))) == 3 * tf(x, y) + 2 * tr(x) * tr(y))

    # 2. brackets are derivations, and the derivation trace identity
    D = D_of(u, v)
    report("[L_u,L_v] is a derivation", check_derivation(D))
    p, q = rvV(), rvV()
    report("tr_J([L_p,L_q] D) = 3<Dp,q>",
           mtrace(matmat(bracket(L(p), L(q)), D)) == 3 * tf(matvec(D, p), q))

    # 3. beta beta* = 9 I on f_4
    #    beta beta* D = -3 sum_a [L_{b_a}, L_{D b_a}]
    def f(ba, bad):
        return bracket(L(ba), L(matvec(D, bad)))

    S = sumV(f)
    report("beta beta* = 9 I", matscale(-3, S) == matscale(9, D))

    # 4. C C* = (28/3) I_V
    def g(ba, bad):
        return scale(tf(cross(ba, bad), w0), PiV(cross(ba, bad)))

    # careful: C*w = sum_{ab} <b_a x b_b, w> b_a (x) b_b ; CC*w = sum_{ab} <..> PiV(b_a x b_b)
    tot = [F(0)] * DIM
    basV = []
    for k in range(DIM):
        basV.append((basis(k), dual(basis(k))))
    # double sum with the inverse-metric trick on both legs
    def outer_sum():
        acc = [F(0)] * DIM
        # sum_a sum_b  <b_a x b_b, w> PiV(b_a x b_b)
        # = sum_{k,l} <E_k x E_l^vee ... > -- expand both legs by the V-projected
        #   inverse metric tensor; do it by first building the V basis explicitly
        return acc

    # explicit orthogonal basis of V over Q (not normalized); use the
    # metric-corrected double sum instead.
    Vpairs = []
    # rational basis of V: e1-e2, e2-e3, and the 24 off-diagonal coordinates
    b1 = sub(basis(0), basis(1))
    b2 = sub(basis(1), basis(2))
    Vbasis = [b1, b2] + [basis(k) for k in range(3, DIM)]
    # Gram of this basis
    Gm = [[tf(a, b) for b in Vbasis] for a in Vbasis]
    Ginv = inverse(Gm)
    Vdual = []
    for i in range(len(Vbasis)):
        d = [F(0)] * DIM
        for j in range(len(Vbasis)):
            if Ginv[i][j]:
                d = add(d, scale(Ginv[i][j], Vbasis[j]))
        Vdual.append(d)
    # check duality
    ok = all(tf(Vbasis[i], Vdual[j]) == (1 if i == j else 0)
             for i in range(len(Vbasis)) for j in range(len(Vbasis)))
    report("rational dual basis of V", ok)

    acc = [F(0)] * DIM
    for i in range(len(Vbasis)):
        for j in range(len(Vbasis)):
            c1 = cross(Vbasis[i], Vbasis[j])
            c2 = cross(Vdual[i], Vdual[j])
            coef = tf(c2, w0)
            if coef:
                acc = add(acc, scale(coef, PiV(c1)))
    report("C C* = (28/3) I_V", acc == scale(F(28, 3), w0))

    return Vbasis, Vdual


def inverse(Mx):
    n = len(Mx)
    A = [row[:] + [F(1) if i == j else F(0) for j in range(n)]
         for i, row in enumerate(Mx)]
    for c in range(n):
        sel = next(i for i in range(c, n) if A[i][c] != 0)
        A[c], A[sel] = A[sel], A[c]
        inv = F(1) / A[c][c]
        A[c] = [inv * t for t in A[c]]
        for i in range(n):
            if i != c and A[i][c] != 0:
                fct = A[i][c]
                A[i] = [a - fct * b for a, b in zip(A[i], A[c])]
    return [row[n:] for row in A]


if __name__ == "__main__":
    main()
