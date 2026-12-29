"""Saturated certificate for the conditional block of the sparse triple witness.

Integralize the four mixed-cubic rows of A_{p|q,r} by 3, compute the Smith normal
form over Z, and search for an 11x11 coordinate minor of determinant +-2^8.
"""
from fractions import Fraction as F
from itertools import combinations
from albert_exact import *
from witnesses import jacobian
from flag_blocks import row_index, flag_blocks

struct_tensor()


def pk(t):
    return [F(v) for v in t]


P = pk((0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0,
        0, 0, 1, -1, 0, 0, 0, 0))
Q = pk((0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1,
        0, -1, 0, 1, 0, 0, 0, 0))
R = pk((0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0,
        -1, 0, 0, 0, 0, 0, 0, 0))


def smith(Mx):
    """Smith normal form diagonal of an integer matrix."""
    A = [[int(v) for v in row] for row in Mx]
    m, n = len(A), len(A[0])
    res, r, c = [], 0, 0
    while r < m and c < n:
        piv = None
        best = None
        for i in range(r, m):
            for j in range(c, n):
                if A[i][j] and (best is None or abs(A[i][j]) < best):
                    best, piv = abs(A[i][j]), (i, j)
        if piv is None:
            break
        while True:
            i0, j0 = piv
            A[r], A[i0] = A[i0], A[r]
            for row in A:
                row[c], row[j0] = row[j0], row[c]
            changed = False
            for i in range(r + 1, m):
                if A[i][c]:
                    k = A[i][c] // A[r][c]
                    for j in range(c, n):
                        A[i][j] -= k * A[r][j]
                    if A[i][c]:
                        changed = True
            for j in range(c + 1, n):
                if A[r][j]:
                    k = A[r][j] // A[r][c]
                    for i in range(r, m):
                        A[i][j] -= k * A[i][c]
                    if A[r][j]:
                        changed = True
            if not changed:
                break
            best, piv = None, None
            for i in range(r, m):
                for j in range(c, n):
                    if A[i][j] and (best is None or abs(A[i][j]) < best):
                        best, piv = abs(A[i][j]), (i, j)
        res.append(abs(A[r][c]))
        r += 1
        c += 1
    # make the divisibility chain
    changed = True
    while changed:
        changed = False
        for i in range(len(res) - 1):
            if res[i] and res[i + 1] % res[i]:
                import math
                g = math.gcd(res[i], res[i + 1])
                l = res[i] * res[i + 1] // g
                res[i], res[i + 1] = g, l
                changed = True
    return res


def main():
    rows_all, labels = jacobian([P, Q, R])
    unary, pair = row_index(3)
    # conditional block for p given q,r : I(p), I(p,q), I(p,r)
    rb = unary[0] + pair[(0, 1)] + pair[(0, 2)]
    print("row bundle for A_{p|q,r}:", [labels[i] for i in rb])
    cols = list(range(0, 27))                     # p's own coordinates
    A = [[rows_all[i][c] for c in cols] for i in rb]
    # the mixed-cubic rows are the d_N rows of each pair: positions 4,5 and 8,9
    mixed = [4, 5, 8, 9]
    print("rows scaled by 3:", [labels[rb[i]] for i in mixed])
    Ai = [row[:] for row in A]
    for i in mixed:
        Ai[i] = [3 * v for v in Ai[i]]
    assert all(v.denominator == 1 for row in Ai for v in row), "not integral"
    d = smith(Ai)
    print("Smith normal form diagonal:", d)
    from math import prod
    print("product of elementary divisors:", prod(d))
    print("cokernel of Z^11 <- image :", "(Z/2)^%d" % sum(1 for v in d if v == 2))

    # the original selected columns (one-based 1..10, 14 -> zero-based 0..9, 13)
    orig = list(range(0, 10)) + [13]
    print("original 11x11 integral minor det:",
          determinant([[Ai[i][c] for c in orig] for i in range(11)]))
    # search for a saturated minor of determinant +-2^8
    target = 256
    found = []
    base = list(range(0, 12))
    for swap_out in range(11):
        for swap_in in range(10, 27):
            cand = orig[:swap_out] + orig[swap_out + 1:] + [swap_in]
            cand = sorted(set(cand))
            if len(cand) != 11:
                continue
            dd = determinant([[Ai[i][c] for c in cand] for i in range(11)])
            if abs(dd) == target:
                found.append((cand, dd))
    if found:
        cand, dd = found[0]
        print("saturated 11x11 minor: zero-based columns", cand)
        print("   one-based columns", [c + 1 for c in cand], " det =", dd)
        print("   rational (undoing the 3^4):", F(dd, 81))
    else:
        print("no adjacent minor of determinant 256 among single swaps")

    # rank over F_7 of the full 11x27 block
    def rank_mod(Mx, p):
        A2 = [[int(v) % p for v in row] for row in Mx]
        m, n, r = len(A2), len(A2[0]), 0
        for c in range(n):
            piv = next((i for i in range(r, m) if A2[i][c] % p), None)
            if piv is None:
                continue
            A2[r], A2[piv] = A2[piv], A2[r]
            inv = pow(A2[r][c], p - 2, p)
            A2[r] = [(v * inv) % p for v in A2[r]]
            for i in range(m):
                if i != r and A2[i][c] % p:
                    f = A2[i][c]
                    A2[i] = [(a - f * b) % p for a, b in zip(A2[i], A2[r])]
            r += 1
        return r
    print("rank of the 11x27 block over F_7:", rank_mod(Ai, 7))
    print("rank of the original 11x11 minor over F_7:",
          rank_mod([[Ai[i][c] for c in orig] for i in range(11)], 7))
    print("rank over F_3:", rank_mod(Ai, 3), " over F_5:", rank_mod(Ai, 5))


if __name__ == "__main__":
    main()
