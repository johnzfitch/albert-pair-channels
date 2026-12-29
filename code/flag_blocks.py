"""Nested-support (flag) factorization of the exact invariant Jacobians."""
from fractions import Fraction as F
from albert_exact import *
from witnesses import W1, W2, jacobian, submatrix, positivity

struct_tensor()

# row indices produced by jacobian() for n elements, in its own order
#   unary:  3 per element, elements in order 0,1,...,n-1
#   pairs:  4 per unordered pair, pairs in order (0,1),(0,2),...,(1,2),...


def row_index(n):
    unary, pair, r = {}, {}, 0
    for i in range(n):
        unary[i] = list(range(r, r + 3)); r += 3
    for i in range(n):
        for j in range(i + 1, n):
            pair[(i, j)] = list(range(r, r + 4)); r += 4
    return unary, pair


def flag_blocks(n, order):
    """order: element indices from first-introduced to last.
    Returns (row bundles, column bundles) in flag order."""
    unary, pair = row_index(n)
    rows, cols = [], []
    for t, el in enumerate(order):
        bundle = list(unary[el])
        for prev in order[:t]:
            key = (min(el, prev), max(el, prev))
            bundle += pair[key]
        rows.append(bundle)
    return rows


def det_blocks(elems, order, colgroups, label):
    rows_all, _ = jacobian(elems)
    rb = flag_blocks(len(elems), order)
    sizes = [len(b) for b in rb]
    print(f"{label}: flag order {order}, row-bundle sizes {sizes}, "
          f"column-bundle sizes {[len(c) for c in colgroups]}")
    assert sizes == [len(c) for c in colgroups], "block sizes do not match"
    # check strict lower-triangularity: bundle t must vanish on column groups > t
    ok = True
    for t in range(len(rb)):
        for u in range(t + 1, len(colgroups)):
            blk = [[rows_all[i][c] for c in colgroups[u]] for i in rb[t]]
            if any(any(v != 0 for v in row) for row in blk):
                ok = False
                print(f"   NONZERO upper block at (row bundle {t}, col group {u})")
    print("   strictly block lower triangular:", ok)
    dets = []
    for t in range(len(rb)):
        blk = [[rows_all[i][c] for c in colgroups[t]] for i in rb[t]]
        d = determinant(blk)
        dets.append(d)
        print(f"   det D_{t} ({len(blk)}x{len(blk)}) = {d}")
    prod = F(1)
    for d in dets:
        prod *= d
    print(f"   product = {prod}")
    # full reordered minor
    rr = [i for b in rb for i in b]
    cc = [c for g in colgroups for c in g]
    full = [[rows_all[i][c] for c in cc] for i in rr]
    print(f"   det of the reordered minor = {determinant(full)}")
    return dets, prod


if __name__ == "__main__":
    # W1 = [p, q, k]; flag order k, q, p  (element indices 2, 1, 0)
    Ck = [54, 55, 56]
    Cq = list(range(27, 34))
    Cp = list(range(0, 11))
    det_blocks(W1, [2, 1, 0], [Ck, Cq, Cp], "W1 (3+7+11)")
    print()
    # W2 = [p, q]; flag order q, p  (element indices 1, 0)
    Cq2 = [27, 28, 29]
    Cp2 = list(range(0, 7))
    det_blocks(W2, [1, 0], [Cq2, Cp2], "W2 (3+7)")
