"""W3 (five instantiated channel maps, exact rank 5) and the general (r,d) lemma."""
from fractions import Fraction as F
from albert_exact import *
from returns import A1, A26, A52, A273, A324, VB, VD, inverse

struct_tensor()

T1 = [
    [F(-3), F(1), F(2), F(2), F(1), F(-3), F(3), F(-1), F(-1), F(0), F(1),
     F(-1), F(2), F(2), F(-1), F(3), F(-2), F(1), F(3),
     F(1), F(2), F(0), F(-2), F(1), F(-3), F(3), F(2)],
    [F(-2), F(4), F(-2), F(-3), F(1), F(-2), F(-2), F(-2), F(0), F(0), F(0),
     F(0), F(-1), F(-3), F(-3), F(2), F(-3), F(-2), F(-3),
     F(3), F(2), F(0), F(-1), F(3), F(0), F(-1), F(-3)],
    [F(-8, 3), F(4, 3), F(4, 3), F(2), F(3), F(3), F(-2), F(0), F(-2), F(-1),
     F(-1), F(3), F(0), F(2), F(-2), F(-3), F(0), F(1), F(-1),
     F(-2), F(3), F(1), F(-3), F(0), F(2), F(-1), F(-1)],
]

T2 = [
    [F(-2), F(1), F(1), F(3), F(-1), F(-3), F(-2), F(0), F(-3), F(-1), F(-3),
     F(-2), F(3), F(-3), F(2), F(0), F(1), F(1), F(1),
     F(3), F(0), F(0), F(-1), F(3), F(2), F(-2), F(-3)],
    [F(2, 3), F(5, 3), F(-7, 3), F(-2), F(1), F(-3), F(2), F(2), F(-1), F(0),
     F(1), F(-1), F(3), F(1), F(2), F(-2), F(-1), F(-3), F(-2),
     F(-1), F(2), F(-1), F(-2), F(3), F(1), F(0), F(0)],
    [F(-1, 3), F(5, 3), F(-4, 3), F(-3), F(0), F(3), F(3), F(-2), F(1), F(1),
     F(0), F(-3), F(-3), F(2), F(-1), F(1), F(-1), F(0), F(0),
     F(-3), F(-3), F(-1), F(0), F(-1), F(-3), F(2), F(3)],
]

MAPS = [("A1", A1), ("A26", A26), ("A52", A52), ("A273", A273), ("A324", A324)]


def w3():
    for tag, T in (("triple 1", T1), ("triple 2", T2)):
        assert all(tr(t) == 0 for t in T), tag + " not traceless"
    print("PASS both W3 triples are traceless")
    cols = []
    for _, fn in MAPS:
        col = []
        for T in (T1, T2):
            col.extend(fn(T[0], T[1], T[2]))
        cols.append(col)
    rows = list(map(list, zip(*cols)))          # 54 x 5
    rank, _ = rank_and_pivots(list(map(list, zip(*rows))))
    print("W3 stacked action: rank", rank, "over the 5 channels")
    # greedily select 5 independent output coordinates
    chosen, cur = [], []
    for i, row in enumerate(rows):
        trial = cur + [row]
        r2, _ = rank_and_pivots([t[:] for t in trial])
        if r2 == len(trial):
            cur, chosen = trial, chosen + [i]
        if len(chosen) == 5:
            break
    det = determinant([rows[i] for i in chosen])
    print("W3 pivot output coordinates:", chosen)
    print("W3 5x5 minor determinant:", det)
    return rank, chosen, det


# ------------------------------------------------- general rank-r, degree-d
def jordan_Hr(r, d):
    """Structure of H_r(K), dim K = d, as eigenvalue data of L_x on a frame.

    Only the spectral data needed for the trace lemma is required, so this is
    computed from the Peirce decomposition rather than from a model of K.
    """
    dim = r + d * r * (r - 1) // 2
    return dim


def trace_lemma(r, d):
    """tr_J(L_x^2) at x = e_1 - e_2 and at x = e, solved for (a,b)."""
    # x = e_1 - e_2 : L_x is 1 on Re_1, -1 on Re_2, 0 on Re_c (c>=3);
    #   0 on J_12 ; +1/2 on J_{1c}, -1/2 on J_{2c} (c>=3) ; 0 on J_{cc'}
    t1 = F(1) + F(1) + (r - 2) * d * F(1, 4) + (r - 2) * d * F(1, 4)
    q1 = F(2)                                   # <x,x> = tr(x^2)
    a = t1 / q1
    # x = e : L_e = I
    dim = jordan_Hr(r, d)
    # a*r + b*r^2 = dim
    b = (F(dim) - a * r) / (r * r)
    return a, b


def run_general():
    print("general Euclidean Jordan trace lemma  tr(L_x L_y) = a<x,y> + b tr x tr y")
    ok = True
    for r in (2, 3, 4, 5):
        for d in (1, 2, 4, 8):
            a, b = trace_lemma(r, d)
            pred_a = 1 + F(d * (r - 2), 4)
            pred_b = F(d, 4)
            good = (a == pred_a and b == pred_b)
            ok = ok and good
            if r == 3:
                print(f"   r={r} d={d}: a={a} b={b}   (a=(d+4)/4 -> {F(d+4,4)})",
                      "ok" if good else "MISMATCH")
    print(("PASS " if ok else "FAIL ")
          + "a_{r,d} = 1 + d(r-2)/4 and b = d/4 for r=2..5, d=1,2,4,8")
    # cross-check r=3,d=8 against the exact 27-dimensional model
    import random
    rnd = random.Random(3)
    def rvv():
        return vec(*[rnd.randint(-2, 2) for _ in range(3)],
                   tuple(F(rnd.randint(-2, 2)) for _ in range(8)),
                   tuple(F(rnd.randint(-2, 2)) for _ in range(8)),
                   tuple(F(rnd.randint(-2, 2)) for _ in range(8)))
    x, y = rvv(), rvv()
    a, b = trace_lemma(3, 8)
    print(("PASS " if mtrace(matmat(L(x), L(y))) == a * tf(x, y) + b * tr(x) * tr(y)
           else "FAIL ") + "the general formula reproduces the H_3(O) model")
    # CC* law
    print("cross-product Schur law  CC* = (dim J + 1)/3 :",
          [(d, F(3 + 3 * d + 1, 3)) for d in (1, 2, 4, 8)])


if __name__ == "__main__":
    w3()
    run_general()
