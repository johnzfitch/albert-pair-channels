"""arity_rank.py --- the generic rank of the unary and pairwise words on J^n is min(P_n, Q_n)
for every n >= 3, with P_n = 2n^2 + n and Q_n = 27n - 52 (Proposition 7.6).

Exact arithmetic.  Python standard library and albert_exact.py only.

Words: tr p, sigma_2(p), N(p) for each input, and <p,q>, d_N(p,p,q), d_N(p,q,q), <p^#,q^#>
for each unordered pair.  The script takes 12 inputs with integer entries in {-2,...,2} and
computes three ranks.  Each one is computed modulo a prime, after the denominators are cleared
row by row, and is a lower bound for the rank over Q, hence for the generic rank.

  (a) the 210 words of the first 10 inputs have rank 210.
      So they are independent, and so are the words of any n <= 10 inputs: rank P_n.
  (b) the 253 words of the first 11 inputs have rank 245 = Q_11.
  (c) the 47 words that contain the 12th input have 47 gradients in this input, of rank 27.
      The words of the other inputs do not depend on it.  So each input after the 11th
      raises the rank by at least 27, and the generic rank is at least 245 + 27(n - 11) = Q_n.

The upper bound is min(P_n, Q_n) for n >= 3: there are P_n words, and the words are constant on
the F_4-orbits, which have dimension 52 because a generic triple has a trivial stabilizer.

Three controls: the gradients against exact difference quotients, the gradients against the
directions of the orbit, and the rank at a pair (n = 2), which is 10.
"""
import random
from fractions import Fraction as F
from math import lcm

import albert_exact as A

P = 2 ** 61 - 1
SEED = 20261017
fails = 0


def report(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)


def g(v):
    """The gradient of x -> <v, x> in packed coordinates."""
    return [a * b for a, b in zip(A.GRAM, v)]


def words(xs):
    """The values of the P_n words, in the order of jacobian()."""
    sh = [A.adjoint(x) for x in xs]
    out = []
    for k, x in enumerate(xs):
        out += [A.tr(x), A.tr(sh[k]), A.tf(x, sh[k]) / 3]
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            out += [A.tf(xs[i], xs[j]), A.tf(sh[i], xs[j]) / 3, A.tf(sh[j], xs[i]) / 3,
                    A.tf(sh[i], sh[j])]
    return out


def jacobian(xs):
    """Exact Jacobian: one row for each word, 27 columns for each input; and the inputs in it."""
    n = len(xs)
    sh = [A.adjoint(x) for x in xs]
    rows, support = [], []

    def put(blocks):
        r = [F(0)] * (27 * n)
        for k, v in blocks.items():
            r[27 * k:27 * k + 27] = v
        rows.append(r)
        support.append(set(blocks))
    for k, x in enumerate(xs):
        put({k: g(A.E)})
        put({k: A.sub(A.scale(A.tr(x), g(A.E)), g(x))})
        put({k: g(sh[k])})
    for i in range(n):
        for j in range(i + 1, n):
            p, q = xs[i], xs[j]
            c = A.cross(p, q)
            put({i: g(q), j: g(p)})
            put({i: A.scale(F(1, 3), g(c)), j: A.scale(F(1, 3), g(sh[i]))})
            put({i: A.scale(F(1, 3), g(sh[j])), j: A.scale(F(1, 3), g(c))})
            put({i: g(A.cross(p, sh[j])), j: g(A.cross(q, sh[i]))})
    return rows, support


def rank_mod(rows, p=P):
    """The rank modulo p after the denominators of each row are cleared."""
    M = []
    for r in rows:
        m = lcm(*(x.denominator for x in r))
        M.append([int(x * m) % p for x in r])
    rk = 0
    for c in range(len(M[0])):
        s = next((i for i in range(rk, len(M)) if M[i][c]), None)
        if s is None:
            continue
        M[rk], M[s] = M[s], M[rk]
        inv = pow(M[rk][c], -1, p)
        top = [x * inv % p for x in M[rk]]
        for i in range(rk + 1, len(M)):
            f = M[i][c]
            if f:
                M[i] = [(x - f * y) % p for x, y in zip(M[i], top)]
        rk += 1
        if rk == len(M):
            break
    return rk


rng = random.Random(SEED)
X = [[F(rng.randint(-2, 2)) for _ in range(27)] for _ in range(12)]

# controls
xs = X[:3]
J3, _ = jacobian(xs)
h = [[F(rng.randint(-2, 2)) for _ in range(27)] for _ in xs]
val = {t: words([A.add(x, A.scale(t, v)) for x, v in zip(xs, h)]) for t in (-2, -1, 1, 2)}
diff = [(8 * (b - a) - (d - c)) / 12 for c, a, b, d in zip(val[-2], val[-1], val[1], val[2])]
flat = [v for u in h for v in u]
report("the gradients agree with exact five-point quotients along a direction (n = 3)",
       diff == [sum(a * b for a, b in zip(r, flat)) for r in J3])
ok = True
for _ in range(4):
    a, b = ([F(rng.randint(-2, 2)) for _ in range(27)] for _ in range(2))
    d = [v for x in xs for v in A.sub(A.jordan_fast(a, A.jordan_fast(b, x)),
                                      A.jordan_fast(b, A.jordan_fast(a, x)))]
    ok &= any(d) and all(sum(u * v for u, v in zip(r, d)) == 0 for r in J3)
report("the gradients vanish on the orbit directions ([L_a, L_b]x) at four pairs a, b", ok)
r2 = rank_mod(jacobian(X[:2])[0])
report("rank 10 at a pair (n = 2)", r2 == 10, "rank %d" % r2)
r3 = rank_mod(J3)
report("rank 21 at a triple (n = 3)", r3 == 21, "rank %d" % r3)

# the certificate
J, sup = jacobian(X)
first = lambda n: [r[:27 * n] for r, s in zip(J, sup) if max(s) < n]
a, b = first(10), first(11)
last = [r[27 * 11:] for r, s in zip(J, sup) if 11 in s]
ra, rb, rc = rank_mod(a), rank_mod(b), rank_mod(last)
report("(a) the %d words of 10 inputs are independent" % len(a), ra == len(a) == 210, "rank %d" % ra)
report("(b) the %d words of 11 inputs have rank 27*11 - 52 = 245" % len(b), rb == 245, "rank %d" % rb)
report("(c) the %d words with the 12th input have gradients in it of rank 27" % len(last), rc == 27,
       "rank %d" % rc)
r12 = rank_mod(J)
report("the %d words of 12 inputs have rank 27*12 - 52 = 272, as (b) and (c) give" % len(J),
       r12 == 272, "rank %d" % r12)
print("ranks modulo 2^61 - 1; inputs with entries in {-2,...,2}, seed %d" % SEED)
raise SystemExit(fails > 0)
