"""second_model.py --- the model J = H_3(C) + M_3(C), and the compact factor in it.

Exact rational arithmetic; Python standard library and albert_exact.py only.

An octonion is written as (z, v) in C + C^3.  For x in J the diagonal and the parts in C of the
off-diagonal entries form the Hermitian matrix y, and the parts in C^3 of the entries a, b, c are
the columns of the matrix m.  The script checks

  (1) the product of J in these coordinates (display (6.1) of the paper), on all pairs of a basis:
        (y,m)^2 = (y^2 + tr(m*m) 1 - m*m,  m((tr y) 1 - y) - adj(m)*) ;
  (2) at the pair q = a^2, K = b^2 of exact_polar_pair.py, where a b = s D with s positive definite
      and D = diag(i, (4-3i)/5, (3-4i)/5), that U = P(s^-1) P(a) P(b), computed as a 27 x 27 matrix,
      is (y,m) -> (D y D*, m D*) on a basis (Theorem 6.15(4)), and tr U^k, k = 1, ..., 4;
  (3) the three relations between s, tr U, ..., tr U^4 of Corollary 6.27, as polynomial identities
      in x and y (both sides have degree at most 6 in x and in y; they agree on a 10 x 10 grid).
"""
from fractions import Fraction as F

import albert_exact as A

fails = 0
R3 = range(3)


def report(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)


# ---------------------------------------------------------------- complex 3 x 3 matrices over Q(i)
# a Gaussian rational is a pair (re, im)
def cadd(u, v): return (u[0] + v[0], u[1] + v[1])
def csub(u, v): return (u[0] - v[0], u[1] - v[1])
def cmul(u, v): return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0])
def conj(u): return (u[0], -u[1])


Z, ONE = (F(0), F(0)), (F(1), F(0))


def c(u): return u if isinstance(u, tuple) else (F(u), F(0))
def mat(rows): return [[(F(c(u)[0]), F(c(u)[1])) for u in r] for r in rows]
def mm(X, Y): return [[cadd(cadd(cmul(X[i][0], Y[0][j]), cmul(X[i][1], Y[1][j])), cmul(X[i][2], Y[2][j]))
                       for j in R3] for i in R3]
def ma(X, Y): return [[cadd(X[i][j], Y[i][j]) for j in R3] for i in R3]
def ms(X, Y): return [[csub(X[i][j], Y[i][j]) for j in R3] for i in R3]
def scal(t, X): return [[cmul(c(t), u) for u in r] for r in X]
def star(X): return [[conj(X[j][i]) for j in R3] for i in R3]
def trace(X): return cadd(cadd(X[0][0], X[1][1]), X[2][2])


I3 = mat([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
O3 = mat([[0, 0, 0], [0, 0, 0], [0, 0, 0]])


def adj(X):
    """The adjugate: the transposed matrix of cofactors, X adj(X) = det(X) 1."""
    out = [[None] * 3 for _ in R3]
    for i in R3:
        for j in R3:
            p, q = [k for k in R3 if k != i], [k for k in R3 if k != j]
            d = csub(cmul(X[p[0]][q[0]], X[p[1]][q[1]]), cmul(X[p[0]][q[1]], X[p[1]][q[0]]))
            out[j][i] = d if (i + j) % 2 == 0 else csub(Z, d)
    return out


def det(X): return trace(scal(F(1, 3), mm(X, adj(X))))


# ------------------------------------------------------------------------- the coordinates (y, m)
def octonion(z, v):
    """(z, v) in C + C^3 as an octonion of albert_exact.py."""
    return (z[0], z[1], v[0][0], v[0][1], v[1][0], v[1][1], v[2][0], -v[2][1])


def pack(y, m):
    """The element of J with the coordinates (y, m)."""
    col = lambda k: [m[i][k] for i in R3]
    return A.vec(y[0][0][0], y[1][1][0], y[2][2][0],
                 octonion(y[1][2], col(0)), octonion(y[2][0], col(1)), octonion(y[0][1], col(2)))


def square(y, m):
    g = mm(star(m), m)
    t = trace(y)
    return (ma(mm(y, y), ms(scal(trace(g), I3), g)),
            ms(mm(m, ms(scal(t, I3), y)), star(adj(m))))


def plus(u, v): return ma(u[0], v[0]), ma(u[1], v[1])


BASIS = []
for i in R3:
    BASIS.append((mat([[int(r == k == i) for k in R3] for r in R3]), O3))
for i, j in ((0, 1), (1, 2), (2, 0)):
    for z in (ONE, (F(0), F(1))):
        BASIS.append(([[z if (r, k) == (i, j) else conj(z) if (r, k) == (j, i) else Z for k in R3]
                       for r in R3], O3))
for i in R3:
    for j in R3:
        for z in (ONE, (F(0), F(1))):
            BASIS.append((O3, [[z if (r, k) == (i, j) else Z for k in R3] for r in R3]))


def rank(rows):
    rows, rk = [list(r) for r in rows], 0
    for k in range(len(rows[0])):
        s = next((i for i in range(rk, len(rows)) if rows[i][k]), None)
        if s is None:
            continue
        rows[rk], rows[s] = rows[s], rows[rk]
        for i in range(rk + 1, len(rows)):
            f = rows[i][k] / rows[rk][k]
            if f:
                rows[i] = [x - f * y for x, y in zip(rows[i], rows[rk])]
        rk += 1
    return rk


vecs = [pack(*u) for u in BASIS]
report("(1) the 27 coordinate vectors of (y, m) are a basis of J", len(vecs) == 27 == rank(vecs))
sq = [square(*u) for u in BASIS]
ok = all(pack(*sq[i]) == A.jordan(vecs[i], vecs[i]) for i in range(27))
report("    the square of (y, m) is the square in J on the basis", ok)
bad = 0
for i in range(27):
    for j in range(i):
        s2 = square(*plus(BASIS[i], BASIS[j]))
        w = A.add(vecs[i], vecs[j])
        bad += pack(*s2) != A.jordan(w, w)
report("    and on the sums of two basis vectors, so everywhere", bad == 0, "351 pairs")

# --------------------------------------------------------------- (2) one exact compact factor
a = mat([[100, (89, 16), (-62, 20)], [(89, -16), 104, (-44, 30)], [(-62, -20), (-44, -30), 47]])
b = mat([[105, (-80, 10), (70, 40)], [(-80, -10), 75, (-42, -44)], [(70, -40), (-42, 44), 75]])
s = mat([[1710, (1140, -855), -1140], [(1140, 855), 1710, (-570, -570)], [-1140, (-570, 570), 855]])
D = mat([[(0, 1), 0, 0], [0, (F(4, 5), F(-3, 5)), 0], [0, 0, (F(3, 5), F(-4, 5))]])


def posdef(X):
    return (X == star(X) and X[0][0][0] > 0 and det(X)[0] > 0
            and csub(cmul(X[0][0], X[1][1]), cmul(X[0][1], X[1][0]))[0] > 0)


report("(2) a, b, s are positive definite, a b = s D, D D* = 1 and det D = 1",
       all(map(posdef, (a, b, s))) and mm(a, b) == mm(s, D) and mm(D, star(D)) == I3 and det(D) == ONE)
si = scal(1 / det(s)[0], adj(s))
S = A.matvec(A.P(pack(a, O3)), pack(mm(b, b), O3))
report("    s^2 = P(a) b^2 in J", S == pack(mm(s, s), O3))
U = A.matmat(A.P(pack(si, O3)), A.matmat(A.P(pack(a, O3)), A.P(pack(b, O3))))
report("    U = P(s^-1)P(a)P(b) is (y, m) -> (D y D*, m D*) on the basis",
       all(A.matvec(U, v) == pack(mm(mm(D, y), star(D)), mm(m, star(D))) for v, (y, m) in zip(vecs, BASIS)))
control = sum(A.matvec(U, v) != pack(mm(mm(D, y), star(D)), mm(m, D)) for v, (y, m) in zip(vecs, BASIS))
report("    control: with m D in the place of m D* it fails", control > 0, "at %d basis vectors" % control)
T, W = [], A.eye()
for k in range(4):
    W = A.matmat(W, U)
    T.append(A.mtrace(W))
x = trace(D)
S1, R1 = 2 * x[0], x[0] ** 2 + x[1] ** 2
report("    tr U = r + 3s with s = 2 Re tr D, r = |tr D|^2", T[0] == R1 + 3 * S1,
       "s = %s, r = %s, tr U^k = %s" % (S1, R1, ", ".join(map(str, T))))


# ----------------------------------------------------------------------- (3) the trace relations
def relations(s, T1, T2, T3, T4):
    h = F(1, 2)
    return (s ** 3 + 3 * s ** 2 + h * (T2 - T1 ** 2 + 2 * T1),
            T3 - ((36 - 18 * T1) * s ** 2 + (9 * h * T1 ** 2 - 81 * T1 - 9 * h * T2 + 108) * s
                  - h * T1 ** 3 + 57 * h * T1 ** 2 + 3 * h * T1 * T2 - 69 * T1 - 33 * h * T2 + 27),
            T4 - ((-30 * T1 ** 2 + 48 * T1 + 6 * T2) * s ** 2
                  + (6 * T1 ** 3 - 132 * T1 ** 2 - 6 * T1 * T2 + 144 * T1 + 24 * T2) * s
                  - h * T1 ** 4 + 48 * T1 ** 3 + T1 ** 2 * T2 - 102 * T1 ** 2 - 32 * T1 * T2 + 32 * T1
                  + h * T2 ** 2 + 14 * T2))


def traces(x, y):
    """tr U^m = p_m q_m + 3 (p_m + q_m), m = 1, ..., 4, by the recurrence of Corollary 6.27."""
    p, q = [F(3), x, x * x - 2 * y], [F(3), y, y * y - 2 * x]
    for m in (3, 4):
        p.append(x * p[m - 1] - y * p[m - 2] + p[m - 3])
        q.append(y * q[m - 1] - x * q[m - 2] + q[m - 3])
    return [p[m] * q[m] + 3 * (p[m] + q[m]) for m in range(1, 5)]


report("(3) the three relations hold for all x, y (grid 10 x 10)",
       all(relations(F(i + j), *traces(F(i), F(j))) == (0, 0, 0) for i in range(10) for j in range(10)))
report("    and at the traces of the matrix U of (2)", relations(S1, *T) == (0, 0, 0))
raise SystemExit(fails > 0)
