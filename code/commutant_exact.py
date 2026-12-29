"""commutant_exact.py --- the dimensions 82 and 17 of Remark 7.3 in exact arithmetic.

Rational arithmetic; Python standard library and albert_exact.py only.

The pair is q = diag(1, 0, -1) and K with the edge entries a = c = 1 and b = i.  The element q has
three distinct eigenvalues, two edges of K are 1 and the third one has a part outside the real line,
so the pair is generic (proof of Theorem 6.3).  The script computes, over Q,

  h = {D in f4 : Dq = DK = 0},  J^H = the common kernel of h,  the centralizer of h in f4,
  the commutant of h in End(J) and in End(V), and in End(V) the operators that are symmetric or
  skew for the trace form.

H is connected, so an operator commutes with H exactly when it commutes with h.  The space
str(J)^H is L(J^H) + (centralizer of h in f4).
"""
from fractions import Fraction as F

import albert_exact as A

fails = 0
N = A.DIM


def report(name, value, expected):
    global fails
    fails += value != expected
    print("%s %s  %s" % ("PASS" if value == expected else "FAIL", name, value), flush=True)


def reduce_rows(rows, ncol):
    """Row reduction over Q of sparse rows (dicts); returns the pivots {column: row}."""
    piv = {}
    for r in rows:
        r = {k: v for k, v in r.items() if v}
        while r:
            c = min(r)
            if c not in piv:
                t = r[c]
                piv[c] = {k: v / t for k, v in r.items()}
                break
            f = r[c]
            for k, v in piv[c].items():
                w = r.get(k, 0) - f * v
                if w:
                    r[k] = w
                else:
                    r.pop(k, None)
    return piv


def nullspace(rows, ncol):
    piv = reduce_rows(rows, ncol)
    out = []
    for free in (c for c in range(ncol) if c not in piv):
        v = {free: F(1)}
        for c in sorted(piv, reverse=True):
            t = -sum(w * v.get(k, 0) for k, w in piv[c].items() if k != c)
            if t:
                v[c] = t
        out.append(v)
    return out


sparse = lambda M: {(i, j): M[i][j] for i in range(N) for j in range(N) if M[i][j]}

# a basis of f4 from the brackets [L_i, L_j]
Ls = [A.L(A.basis(i)) for i in range(N)]
ders, piv = [], {}
for i in range(N):
    for j in range(i):
        D = sparse(A.bracket(Ls[i], Ls[j]))
        r = {k * N + l: v for (k, l), v in D.items()}
        while r:                                    # reduce against the pivots found so far
            c = min(r)
            if c not in piv:
                piv[c] = {k: v / r[c] for k, v in r.items()}
                ders.append(D)
                break
            f = r[c]
            for k, v in piv[c].items():
                w = r.get(k, 0) - f * v
                if w:
                    r[k] = w
                else:
                    r.pop(k, None)
report("dim f4", len(ders), 52)

one, im = A.ONE8, (F(0), F(1)) + (F(0),) * 6
q, K = A.vec(1, 0, -1), A.vec(0, 0, 0, one, im, one)


def apply(D, x):
    out = [F(0)] * N
    for (i, j), v in D.items():
        out[i] += v * x[j]
    return out


cols = [apply(D, q) + apply(D, K) for D in ders]
st = nullspace([{k: cols[k][r] for k in range(52) if cols[k][r]} for r in range(2 * N)], 52)
H = []
for v in st:
    M = {}
    for k, t in v.items():
        for ij, w in ders[k].items():
            M[ij] = M.get(ij, 0) + t * w
    H.append({ij: w for ij, w in M.items() if w})
report("dim h (so the orbit of the pair has dimension 44)", len(H), 8)

rows = []
for M in H:
    by = {}
    for (i, j), v in M.items():
        by.setdefault(i, {})[j] = v
    rows += by.values()
fixed = N - len(reduce_rows(rows, N))
report("dim J^H", fixed, 9)


def product(X, Y):
    by = {}
    for (k, j), v in Y.items():
        by.setdefault(k, []).append((j, v))
    out = {}
    for (i, k), v in X.items():
        for j, w in by.get(k, ()):
            out[i, j] = out.get((i, j), 0) + v * w
    return out


rows = []
for M in H:
    eq = {}
    for k, D in enumerate(ders):
        XY, YX = product(M, D), product(D, M)
        for ij in set(XY) | set(YX):
            t = XY.get(ij, 0) - YX.get(ij, 0)
            if t:
                eq.setdefault(ij, {})[k] = t
    rows += eq.values()
cen = 52 - len(reduce_rows(rows, 52))
report("dim of the centralizer of h in f4", cen, 8)
report("dim str(J)^H = 9 + 8", fixed + cen, 17)

# operators X with X M = M X for all M in h; the unknown X[i][j] has the number i N + j
base = []
for M in H:
    row, col = {}, {}
    for (i, j), v in M.items():
        row.setdefault(i, []).append((j, v))
        col.setdefault(j, []).append((i, v))
    for i in range(N):
        for j in range(N):
            r = {}
            for k, v in col.get(j, ()):
                r[i * N + k] = r.get(i * N + k, 0) + v
            for k, v in row.get(i, ()):
                r[k * N + j] = r.get(k * N + j, 0) - v
            base.append(r)
onV = [{i * N + j: F(1) for j in range(3)} for i in range(N)]         # X e = 0
onV += [{i * N + j: F(1) for i in range(3)} for j in range(N)]        # tr(X x) = 0 for all x


def symmetry(sign):
    """<X x, y> = sign <x, X y>, that is G_i X[i][j] = sign G_j X[j][i]."""
    out = []
    for i in range(N):
        for j in range(i + 1):
            r = {i * N + j: A.GRAM[i]}
            r[j * N + i] = r.get(j * N + i, 0) - sign * A.GRAM[j]
            out.append(r)
    return out


dim = lambda extra: N * N - len(reduce_rows(base + extra, N * N))
report("dim of the commutant of h in End(J) = 9^2 + 18", dim([]), 99)
report("dim of the commutant of h in End(V) = 8^2 + 18", dim(onV), 82)
report("    symmetric for the trace form = 36 + 9", dim(onV + symmetry(1)), 45)
report("    skew for the trace form = 28 + 9", dim(onV + symmetry(-1)), 37)
raise SystemExit(fails > 0)
