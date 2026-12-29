"""exact_polar_pair.py --- one pair with an exact compact factor far from the flat locus.

Exact arithmetic over Q(i); Python standard library only.

Hermitian 3 x 3 matrices with Gaussian integer entries, positive definite, with a b = s D and D
diagonal and unitary.  The pair q = a^2, K = b^2 lies in H_3(C), its square roots are a and b, and
the unitary polar factor of q^{1/2} K^{1/2} is D (Theorem 6.15).  The script checks

  (1) a, b, s are positive definite and a b = s D, det D = 1;
      q and K generate H_3(C), so their stabilizer is the SU(3) that fixes H_3(C) pointwise;
  (2) the three factors (x - y)^2, x + y + 2 and Delta(x, y) of Theorem 6.25 are not zero:
      the compact factor is ambiently strongly regular at this pair;
  (3) tr U and tr U^2 have independent differentials there (Corollary 6.32);
  (4) the ten functions of Remark 6.39 have independent differentials there: the
      eigenvalues of q (3), of K (3), two ratios of eigenvalues of P(q^{-1/2})K (2), tr U and
      tr U^2 (2).  The eigenvalues enter through symmetric functions, which are equivalent to them
      because the eigenvalues are distinct (checked by the discriminants).

The derivatives are taken inside H_3(C), in the 18 real directions of (a, b).  The derivative of s
solves  s ds + ds s = d(a b^2 a), and dD = s^{-1}(d(ab) - ds D).
"""
from fractions import Fraction as F

fails = 0


def report(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""))


class C:
    """Gaussian rationals."""
    __slots__ = ("r", "i")

    def __init__(self, r=0, i=0):
        self.r, self.i = F(r), F(i)

    def __add__(s, o): return C(s.r + o.r, s.i + o.i)
    def __sub__(s, o): return C(s.r - o.r, s.i - o.i)
    def __mul__(s, o): return C(s.r * o.r - s.i * o.i, s.r * o.i + s.i * o.r)
    def conj(s): return C(s.r, -s.i)
    def inv(s):
        n = s.r ** 2 + s.i ** 2
        return C(s.r / n, -s.i / n)
    def __eq__(s, o): return s.r == o.r and s.i == o.i
    def __repr__(s): return "%s%+si" % (s.r, s.i) if s.i else str(s.r)


R3 = range(3)
Z = C()


def M(rows): return [[x if isinstance(x, C) else C(x) for x in r] for r in rows]
def mul(A, B):
    return [[sum((A[i][k] * B[k][j] for k in R3), Z) for j in R3] for i in R3]
def add(A, B): return [[A[i][j] + B[i][j] for j in R3] for i in R3]
def sub(A, B): return [[A[i][j] - B[i][j] for j in R3] for i in R3]
def herm(A): return all(A[i][j] == A[j][i].conj() for i in R3 for j in R3)
def tr(A): return A[0][0] + A[1][1] + A[2][2]
def scal(c, A): return [[C(c) * x for x in r] for r in A]


def det(A):
    return (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
            - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
            + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))


def adj(A):
    c = [[None] * 3 for _ in R3]
    for i in R3:
        for j in R3:
            p, q = [k for k in R3 if k != i], [k for k in R3 if k != j]
            m = A[p[0]][q[0]] * A[p[1]][q[1]] - A[p[0]][q[1]] * A[p[1]][q[0]]
            c[j][i] = m if (i + j) % 2 == 0 else Z - m
    return c


def inv(A):
    d = det(A).inv()
    return [[d * x for x in r] for r in adj(A)]


def posdef(A):
    return herm(A) and A[0][0].r > 0 and (A[0][0] * A[1][1] - A[0][1] * A[1][0]).r > 0 and det(A).r > 0


def solve(rows, rhs):
    """Exact solution of a square real system with several right-hand sides."""
    n = len(rows)
    A = [list(r) + list(b) for r, b in zip(rows, rhs)]
    for c in range(n):
        s = next(i for i in range(c, n) if A[i][c])
        A[c], A[s] = A[s], A[c]
        p = A[c][c]
        A[c] = [x / p for x in A[c]]
        for i in range(n):
            if i != c and A[i][c]:
                f = A[i][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[c])]
    return [r[n:] for r in A]


def rank(rows):
    A, rk = [list(r) for r in rows], 0
    for c in range(len(A[0])):
        s = next((i for i in range(rk, len(A)) if A[i][c]), None)
        if s is None:
            continue
        A[rk], A[s] = A[s], A[rk]
        for i in range(rk + 1, len(A)):
            f = A[i][c] / A[rk][c]
            if f:
                A[i] = [x - f * y for x, y in zip(A[i], A[rk])]
        rk += 1
    return rk


def flat(A): return [t for r in A for x in r for t in (x.r, x.i)]


BASIS = []                                # the nine real directions of the Hermitian matrices
for i in R3:
    BASIS.append([[C(1) if (r, c) == (i, i) else C() for c in R3] for r in R3])
for i, j in ((0, 1), (0, 2), (1, 2)):
    for z in (C(1), C(0, 1)):
        BASIS.append([[z if (r, c) == (i, j) else z.conj() if (r, c) == (j, i) else C()
                       for c in R3] for r in R3])

a = M([[100, C(89, 16), C(-62, 20)], [C(89, -16), 104, C(-44, 30)], [C(-62, -20), C(-44, -30), 47]])
b = M([[105, C(-80, 10), C(70, 40)], [C(-80, -10), 75, C(-42, -44)], [C(70, -40), C(-42, 44), 75]])
s = M([[1710, C(1140, -855), -1140], [C(1140, 855), 1710, C(-570, -570)], [-1140, C(-570, 570), 855]])
D = M([[C(0, 1), 0, 0], [0, C(F(4, 5), F(-3, 5)), 0], [0, 0, C(F(3, 5), F(-4, 5))]])

report("(1) a, b, s are positive definite", posdef(a) and posdef(b) and posdef(s))
report("    a b = s D with D = diag(i, (4-3i)/5, (3-4i)/5) unitary, det D = 1",
       mul(a, b) == mul(s, D) and mul(D, [[D[j][i].conj() for j in R3] for i in R3]) == M([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
       and det(D) == C(1))
x = tr(D)
y = x.conj()
Delta = x * x * y * y - C(4) * x * x * x - C(4) * y * y * y + C(18) * x * y - C(27)
f1, f2 = (x - y) * (x - y), x + y + C(2)
report("(2) (x-y)^2, x+y+2, Delta(x,y) are not zero", f1.r != 0 and f2.r != 0 and Delta.r != 0,
       "x = %s, %s, %s, %s" % (x, f1, f2, Delta))
t1 = (x * y + C(3) * (x + y)).r
print("     tr U = %s = %.4f (27 on the flat locus)" % (t1, float(t1)))

q, K, si, ai = mul(a, a), mul(b, b), inv(s), inv(a)
qi = inv(q)


def coeff(A): return tr(A), tr(adj(A)), det(A)


def disc(A):
    e1, e2, e3 = (z.r for z in coeff(A))
    return e1 ** 2 * e2 ** 2 - 4 * e2 ** 3 - 4 * e1 ** 3 * e3 + 18 * e1 * e2 * e3 - 27 * e3 ** 2


N = mul(qi, K)                             # same eigenvalues as P(q^{-1/2})K
report("    q, K and P(q^{-1/2})K have distinct eigenvalues", all(disc(A) > 0 for A in (q, K, N)))
j2 = lambda A, B: scal(F(1, 2), add(mul(A, B), mul(B, A)))
q2, K2 = mul(q, q), mul(K, K)
words = [M([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), q, q2, K, K2, j2(q, K), j2(q2, K), j2(q, K2), j2(q2, K2)]
report("    the nine words e, q, q^2, K, K^2, qoK, q^2oK, qoK^2, q^2oK^2 span H_3(C): the pair is generic",
       rank([flat(w) for w in words]) == 9)
syl = [flat(add(mul(s, B), mul(B, s))) for B in BASIS]     # the map h -> s h + h s
use = [0, 8, 16, 2, 3, 4, 5, 10, 11]                       # nine independent real coordinates
A9 = [[syl[c][r] for c in range(9)] for r in use]
E = [Z] * 3
cols = []
for side in (0, 1):
    for B in BASIS:
        da, db = (B, scal(0, B)) if side == 0 else (scal(0, B), B)
        dq, dK = add(mul(a, da), mul(da, a)), add(mul(b, db), mul(db, b))
        rhs = add(add(mul(mul(da, K), a), mul(mul(a, dK), a)), mul(mul(a, K), da))
        co = [v[0] for v in solve(A9, [[flat(rhs)[r]] for r in use])]
        ds = scal(0, B)
        for c, H in zip(co, BASIS):
            ds = add(ds, scal(c, H))
        assert add(mul(s, ds), mul(ds, s)) == rhs
        dD = mul(si, sub(add(mul(da, b), mul(a, db)), mul(ds, D)))
        dx, dx2 = tr(dD), C(2) * tr(mul(D, dD))
        x2 = tr(mul(D, D))
        dT1 = 2 * (x.conj() * dx).r + 6 * dx.r
        dT2 = 2 * (x2.conj() * dx2).r + 6 * dx2.r
        dN = sub(mul(qi, dK), mul(mul(mul(qi, dq), qi), K))
        n1, n2, n3 = coeff(N)
        dn1, dn3 = tr(dN), tr(mul(adj(N), dN))
        dn2 = n1 * dn1 - tr(mul(N, dN))
        g1 = 3 * dn1.r / n1.r - dn3.r / n3.r                 # log(e1^3/e3)
        g2 = 3 * dn2.r / n2.r - 2 * dn3.r / n3.r             # log(e2^3/e3^2)
        row = [tr(dq).r, 2 * tr(mul(q, dq)).r, 3 * tr(mul(mul(q, q), dq)).r,
               tr(dK).r, 2 * tr(mul(K, dK)).r, 3 * tr(mul(mul(K, K), dK)).r, g1, g2, dT1, dT2]
        cols.append(row)
J = [list(r) for r in zip(*cols)]
report("(3) tr U and tr U^2 have independent differentials", rank(J[8:]) == 2, "rank %d" % rank(J[8:]))
report("(4) the ten functions of Remark 6.39 have independent differentials",
       rank(J) == 10, "rank %d of 10" % rank(J))
raise SystemExit(fails > 0)
