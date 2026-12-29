"""Exact invariant-Jacobian witnesses W1 (rank 21) and W2 (rank 10)."""
from fractions import Fraction as F
from albert_exact import *

struct_tensor()


# --------------------------------------------------- exact directional deriv.
def dderiv(fun, base, direction):
    """d/dt fun(base + t*direction) at t=0, exact, for polynomial fun of deg<=4."""
    ts = [F(-2), F(-1), F(0), F(1), F(2)]
    vals = [fun([b + t * d for b, d in zip(base, direction)]) for t in ts]
    # 5-point central first derivative, exact for degree <= 4
    return (vals[0] - 8 * vals[1] + 8 * vals[3] - vals[4]) / 12


def grad_check(fun, grad, base, trials=6):
    import random
    rnd = random.Random(5)
    for _ in range(trials):
        d = [F(rnd.randint(-2, 2)) for _ in range(DIM)]
        if dderiv(fun, base, d) != tf(grad, d):
            return False
    return True


# --------------------------------------------------------------- word tables
def words_pair(name):
    """(function of (x,y), gradient wrt x, gradient wrt y)."""
    if name == "ip":
        return (lambda x, y: tf(x, y),
                lambda x, y: y,
                lambda x, y: x)
    if name == "dxxy":
        return (lambda x, y: dN(x, x, y),
                lambda x, y: scale(F(1, 3), cross(x, y)),
                lambda x, y: scale(F(1, 3), adjoint(x)))
    if name == "dxyy":
        return (lambda x, y: dN(x, y, y),
                lambda x, y: scale(F(1, 3), adjoint(y)),
                lambda x, y: scale(F(1, 3), cross(x, y)))
    if name == "adjip":
        return (lambda x, y: tf(adjoint(x), adjoint(y)),
                lambda x, y: cross(x, adjoint(y)),
                lambda x, y: cross(y, adjoint(x)))
    raise KeyError(name)


UNARY = [("tr", tr, lambda m: E),
         ("s2", sigma2, lambda m: sub(scale(tr(m), E), m)),
         ("N", norm_cubic, lambda m: adjoint(m))]


def jacobian(elems):
    """Rows = words, columns = packed coords of the concatenated elements."""
    n = len(elems)
    rows, labels = [], []
    for i, m in enumerate(elems):
        for nm, fun, gr in UNARY:
            g = gr(m)
            row = [F(0)] * (DIM * n)
            for kk in range(DIM):
                row[DIM * i + kk] = GRAM[kk] * g[kk]
            rows.append(row)
            labels.append(f"{nm}({i})")
    for i in range(n):
        for j in range(i + 1, n):
            for nm in ("ip", "dxxy", "dxyy", "adjip"):
                fun, gx, gy = words_pair(nm)
                a, b = gx(elems[i], elems[j]), gy(elems[i], elems[j])
                row = [F(0)] * (DIM * n)
                for kk in range(DIM):
                    row[DIM * i + kk] = GRAM[kk] * a[kk]
                    row[DIM * j + kk] = GRAM[kk] * b[kk]
                rows.append(row)
                labels.append(f"{nm}({i},{j})")
    return rows, labels


def submatrix(rows, cols):
    return [[r[c] for c in cols] for r in rows]


W1 = [
    [F(v) for v in (7, 8, 10, 2, -2, 2, -1, -1, 1, 1, 2, 0, 2, -2, 1, -2, 0, 0,
                    2, -2, -2, -1, -1, 0, -2, -2, 0)],
    [F(v) for v in (10, 11, 8, 0, 2, 0, -1, -1, -2, 1, 2, 2, -1, -2, 0, 2, 1,
                    -2, 0, 1, -2, -1, -2, -1, 1, 2, -2)],
    [F(v) for v in (7, 7, 8, 0, -2, -2, 0, -1, -1, 0, -1, 0, 2, -2, -2, 1, 1, 0,
                    0, -1, 1, -2, -2, 1, -1, -2, 0)],
]

W2 = [
    [F(v) for v in (9, 7, 9, -1, -1, 1, 0, 0, -1, 1, -1, 1, -2, -1, 2, -2, 0,
                    -1, -1, 0, 0, 0, 1, -2, 1, 1, 0)],
    [F(v) for v in (10, 8, 10, 1, 1, 0, 1, 2, -2, 2, 2, -1, 1, 2, 0, 2, 0, -2,
                    1, -2, -2, 2, -1, 0, -2, -2, -1)],
]


def positivity(x):
    return (tr(x), sigma2(x), norm_cubic(x))


def run():
    out = {}
    # gradients first, adversarially
    base = W1[0]
    for nm, fun, gr in UNARY:
        ok = grad_check(fun, gr(base), base)
        print(("PASS " if ok else "FAIL ") + f"gradient of {nm}")
    for nm in ("ip", "dxxy", "dxyy", "adjip"):
        fun, gx, gy = words_pair(nm)
        x, y = W1[0], W1[1]
        okx = grad_check(lambda m: fun(m, y), gx(x, y), x)
        oky = grad_check(lambda m: fun(x, m), gy(x, y), y)
        print(("PASS " if okx and oky else "FAIL ") + f"gradients of {nm}")

    for tag, elems in (("W1", W1), ("W2", W2)):
        certs = [positivity(x) for x in elems]
        print(tag, "positivity certificates:", certs)
        rows, labels = jacobian(elems)
        r, piv = rank_and_pivots(rows)
        print(tag, "rows:", len(rows), " rank:", r, " pivots:", piv)
        det = determinant(submatrix(rows, piv))
        print(tag, "minor determinant:", det)
        out[tag] = dict(certs=certs, rank=r, pivots=piv, det=det, labels=labels)
    return out


if __name__ == "__main__":
    run()
