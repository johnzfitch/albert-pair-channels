"""Exact check of the five value returns A_R and the A/B bridge identities."""
from fractions import Fraction as F
import random
from albert_exact import *

random.seed(20260809)
struct_tensor()


def rv(m=2):
    return vec(random.randint(-m, m), random.randint(-m, m), random.randint(-m, m),
               tuple(F(random.randint(-m, m)) for _ in range(8)),
               tuple(F(random.randint(-m, m)) for _ in range(8)),
               tuple(F(random.randint(-m, m)) for _ in range(8)))


def rvV(m=2):
    return PiV(rv(m))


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


b1 = sub(basis(0), basis(1))
b2 = sub(basis(1), basis(2))
VB = [b1, b2] + [basis(k) for k in range(3, DIM)]
GM = [[tf(a, b) for b in VB] for a in VB]
GI = inverse(GM)
VD = []
for i in range(len(VB)):
    d = [F(0)] * DIM
    for j in range(len(VB)):
        if GI[i][j]:
            d = add(d, scale(GI[i][j], VB[j]))
    VD.append(d)


def pair_1(x, y, z, w):
    return tf(x, y) * tf(z, w) / 26


def pair_26(x, y, z, w):
    return F(3, 28) * tf(PiV(cross(x, y)), PiV(cross(z, w)))


def pair_52(x, y, z, w):
    D1 = bracket(L(x), L(y))
    D2 = bracket(L(z), L(w))
    return F(1, 9) * (-mtrace(matmat(D1, D2)))


def pair_lam(x, y, z, w):
    return (tf(x, z) * tf(y, w) - tf(x, w) * tf(y, z)) / 2


def pair_sym(x, y, z, w):
    return (tf(x, z) * tf(y, w) + tf(x, w) * tf(y, z)) / 2


def A1(x, y, z):
    return scale(tf(x, y) / 26, z)


def A26(x, y, z):
    a = PiV(cross(x, y))
    return scale(F(3, 14), sub(jordan_fast(a, z), scale(tf(a, z) / 3, E)))


def A52(x, y, z):
    D = bracket(L(x), L(y))
    return scale(F(-1, 3), matvec(D, z))


def A273(x, y, z):
    D = bracket(L(x), L(y))
    return add(scale(F(1, 2), sub(scale(tf(x, z), y), scale(tf(y, z), x))),
               scale(F(1, 3), matvec(D, z)))


def A324(x, y, z):
    a = PiV(cross(x, y))
    t1 = scale(F(1, 2), add(scale(tf(x, z), y), scale(tf(y, z), x)))
    t2 = scale(tf(x, y) / 26, z)
    t3 = scale(F(3, 14), sub(jordan_fast(a, z), scale(tf(a, z) / 3, E)))
    return sub(sub(t1, t2), t3)


def check(name, formula, pairing, ntrials=3):
    ok = True
    for _ in range(ntrials):
        x, y, z = rvV(), rvV(), rvV()
        val = formula(x, y, z)
        for w in VB:
            if tf(val, w) != pairing(x, y, z, w):
                ok = False
                break
        if not ok:
            break
    print(("PASS " if ok else "FAIL ") + name)
    return ok


if __name__ == "__main__":
    check("A_1  = <x,y> z / 26", A1, pair_1)
    check("A_26 = (3/14)(a o z - <a,z>e/3),  a = Pi_V(x x y)", A26, pair_26)
    check("A_52 = -(1/3) D z,  D = [L_x,L_y]", A52, pair_52)
    check("A_273 = (1/2)(<x,z>y - <y,z>x) + (1/3) D z", A273,
          lambda x, y, z, w: pair_lam(x, y, z, w) - pair_52(x, y, z, w))
    check("A_324 = (1/2)(<x,z>y + <y,z>x) - A_1 - A_26", A324,
          lambda x, y, z, w: pair_sym(x, y, z, w) - pair_1(x, y, z, w)
          - pair_26(x, y, z, w))

    # value returns land in V
    x, y, z = rvV(), rvV(), rvV()
    for nm, fn in [("A_1", A1), ("A_26", A26), ("A_52", A52),
                   ("A_273", A273), ("A_324", A324)]:
        print(("PASS " if tr(fn(x, y, z)) == 0 else "FAIL ") + nm + " lands in V")

    # bridge: A_52 = -B_52(Pi_52 Theta) z  with B_52(Pi_52 Theta) = D/3
    D = bracket(L(x), L(y))
    print(("PASS " if A52(x, y, z) == scale(-1, matvec(matscale(F(1, 3), D), z))
           else "FAIL ") + "A_52 = -B^iso_52 z")
    # bridge: A_26 = (3/sqrt7) Pi_V(B^iso_26 z),  B^iso_26 = L_a/sqrt28
    #   => A_26 = (3/(sqrt7 sqrt28)) Pi_V(L_a z) = (3/14) Pi_V(a o z)   [rational]
    a = PiV(cross(x, y))
    print(("PASS " if A26(x, y, z) == scale(F(3, 14), PiV(jordan_fast(a, z)))
           else "FAIL ") + "A_26 = (3/14) Pi_V(L_a z)")
    # bridge: A_1 = sqrt(27/26) B^iso_1 z with B^iso_1 = <x,y> I/sqrt702
    #   => coefficient sqrt(27/26)/sqrt(702) = 1/26   [rational after squaring]
    print(("PASS " if F(27, 26) / 702 == F(1, 26) ** 2 else "FAIL ")
          + "bridge constant sqrt(27/26)/sqrt(702) = 1/26")
