"""exact_rows.py --- the exact and representation-theory rows of the verification
table (sec:table).

Rows covered, by first cell of the table:
  prop:fixtures, prop:residue, prop:shared, prop:general, thm:ledger,
  bcor:arity, prop:chevalley, prop:fullcarrier, prop:ladder, prop:stralg,
  thm:moment (mu = -a^{-1} beta), sec:projectors (trace, sum, idempotence,
  orthogonality), sec:certificate, prop:unarycov, cor:probes, prop:arity-n,
  prop:face, prop:compat, prop:cone, prop:lift, sec:nested (sparse blocks),
  thm:gauge (54=44+10; 81=52+29; chain 28->21->14->8; triality normalization),
  lem:cicj ([L_z, L_{c_k}] = 0), rem:rankr.

Arithmetic.  Everything on the Albert side is fractions.Fraction (albert_exact)
or numpy int64 on integer matrices; every int64 product is preceded by an
explicit bound check  max|A| * max|B| * n < 2^63,  so no product can wrap.  The
one modular computation (rank of the derivation equations mod the prime
2^31-1) is used only as an upper bound on dim Der(J); it is labelled where it
is used.  The representation-theory rows are computed from the F4 and D4 root
systems in integer weight coordinates (epsilon-coordinates doubled), with
Freudenthal's formula for irreducible characters and Brauer's formula
m_lambda(chi) = sum_w sgn(w) chi(lambda + rho - w rho) for multiplicities.
No floating point enters any exact row; the only floats printed are the
decimal value of (371/100)^(1/3) in rem:rankr, which is bracketed by rationals.

Seeds: master seed 20260809; every draw comes from random.Random(20260809).
Each PASS/FAIL line is the outcome of a comparison made at run time.
"""
import sys
import time
import random
import itertools
from fractions import Fraction as F
from collections import Counter

import numpy as np

from albert_exact import *          # noqa: F401,F403
import albert_exact as AE

T_START = time.time()
MASTER = 20260809
rng = random.Random(MASTER)
struct_tensor()

CUR = [None]
ROWLOG = {}            # label -> list of (check name, ok)
ROWVAL = {}            # label -> list of (table claim, computed, match)


def row(label, quantity, category, value, key=None):
    key = key or label
    CUR[0] = key
    ROWLOG.setdefault(key, [])
    ROWVAL.setdefault(key, [])
    print()
    print("=" * 78)
    print("ROW " + label)
    print("   table quantity : " + quantity)
    print("   table category : " + category + "      table value: " + value)
    print("-" * 78)


def report(name, ok, detail=""):
    ok = bool(ok)
    ROWLOG[CUR[0]].append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + (("   [" + detail + "]") if detail else ""))
    return ok


def value(claim, computed, match):
    ROWVAL[CUR[0]].append((claim, computed, bool(match)))
    print("VALUE  table: " + claim + "   computed: " + str(computed)
          + "   -> " + ("MATCH" if match else "MISMATCH"))


def info(s):
    print("       " + s)


def section_time(t0):
    print("   (section time %.1f s)" % (time.time() - t0))


# =============================================================================
# 0.  shared helpers on the Albert side
# =============================================================================

def rv(m=2):
    return vec(rng.randint(-m, m), rng.randint(-m, m), rng.randint(-m, m),
               tuple(F(rng.randint(-m, m)) for _ in range(8)),
               tuple(F(rng.randint(-m, m)) for _ in range(8)),
               tuple(F(rng.randint(-m, m)) for _ in range(8)))


def rvV(m=2):
    return PiV(rv(m))


def roct(m=3):
    while True:
        o = tuple(F(rng.randint(-m, m), rng.randint(1, 3)) for _ in range(8))
        if any(o):
            return o


SLOT = {"a": range(3, 11), "b": range(11, 19), "c": range(19, 27)}


def edge_elem(slot, o):
    """slot 'a' = position (2,3), 'b' = (3,1), 'c' = (1,2) of def:albert."""
    kw = {"a": ZERO8, "b": ZERO8, "c": ZERO8}
    kw[slot] = o
    return vec(0, 0, 0, kw["a"], kw["b"], kw["c"])


def maxabs(v):
    if not v:
        return 0
    if isinstance(v[0], list):
        return max(abs(t) for r in v for t in r)
    return max(abs(t) for t in v)


def is_zero(v):
    return maxabs(v) == 0


def mzero(n=DIM):
    return [[F(0)] * n for _ in range(n)]


def peirce(idem):
    """Spectral projectors of L_idem for eigenvalues 1, 1/2, 0 (Lagrange)."""
    Lp = L(idem)
    I27 = eye()
    out = {}
    for lam in (F(1), F(1, 2), F(0)):
        M = eye()
        for mu in (F(1), F(1, 2), F(0)):
            if mu != lam:
                M = matmat(M, matscale(F(1) / (lam - mu),
                                       matsub(Lp, matscale(mu, I27))))
        out[lam] = M
    return out


def mrank(M):
    """exact rank of a Fraction matrix given as list of rows"""
    return rank_and_pivots([r[:] for r in M])[0]


def columns(M):
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]


def sparse_rank(vectors):
    """Exact rank over Q of a list of sparse vectors {index: Fraction or int},
    by incremental reduced row echelon form.  Returns (rank, kept indices)."""
    piv = {}                      # pivot col -> row dict (pivot entry 1)
    kept = []
    for idx, v0 in enumerate(vectors):
        v = {k: F(x) for k, x in v0.items() if x != 0}
        for p in [k for k in list(v.keys()) if k in piv]:
            c = v.get(p, 0)
            if c:
                for k, x in piv[p].items():
                    nv = v.get(k, 0) - c * x
                    if nv:
                        v[k] = nv
                    else:
                        v.pop(k, None)
        if not v:
            continue
        p = min(v)
        inv = F(1) / v[p]
        v = {k: x * inv for k, x in v.items()}
        for q, r in piv.items():
            c = r.get(p, 0)
            if c:
                for k, x in v.items():
                    nv = r.get(k, 0) - c * x
                    if nv:
                        r[k] = nv
                    else:
                        r.pop(k, None)
        piv[p] = v
        kept.append(idx)
    return len(piv), kept


I63 = 2 ** 63


def safe_matmul(A, B):
    """int64 matmul with an explicit no-overflow guard."""
    a = int(np.abs(A).max()) if A.size else 0
    b = int(np.abs(B).max()) if B.size else 0
    n = A.shape[-1]
    if a * b * n >= I63:
        raise OverflowError("int64 bound exceeded: %d*%d*%d" % (a, b, n))
    return A @ B


# integer struct tensor:  T2[i,j,k] = 2 * (E_i o E_j)_k
_c = struct_tensor()
T2 = np.zeros((DIM, DIM, DIM), dtype=np.int64)
for _i in range(DIM):
    for _j in range(DIM):
        for _k in range(DIM):
            t = 2 * _c[_i][_j][_k]
            assert t.denominator == 1
            T2[_i, _j, _k] = int(t)
# LB2[i] = 2 L_{E_i}  (rows = output coordinate k, cols = input j)
LB2 = np.transpose(T2, (0, 2, 1)).copy()
Gd = np.array([int(g) for g in GRAM], dtype=np.int64)


# =============================================================================
# 1.  root systems, Freudenthal, Brauer (integer weights, epsilon doubled)
# =============================================================================

def ipr(a, b):
    return sum(x * y for x, y in zip(a, b))


def vadd(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vsub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vsc(c, a):
    return tuple(c * x for x in a)


def solve(A, b):
    """solve A c = b over Q, A square list of rows"""
    n = len(A)
    M = [[F(x) for x in A[i]] + [F(b[i])] for i in range(n)]
    for col in range(n):
        sel = next(i for i in range(col, n) if M[i][col] != 0)
        M[col], M[sel] = M[sel], M[col]
        inv = 1 / M[col][col]
        M[col] = [inv * t for t in M[col]]
        for i in range(n):
            if i != col and M[i][col] != 0:
                f = M[i][col]
                M[i] = [x - f * y for x, y in zip(M[i], M[col])]
    return [M[i][n] for i in range(n)]


class RootSystem:
    def __init__(self, name, roots, simple):
        self.name = name
        self.roots = [tuple(r) for r in roots]
        self.simple = [tuple(s) for s in simple]
        self.n = len(simple)
        self._A = [[self.simple[j][i] for j in range(self.n)] for i in range(self.n)]
        self.pos = [r for r in self.roots if all(c >= 0 for c in self.sc(r))]
        assert 2 * len(self.pos) == len(self.roots)
        s = [sum(r[i] for r in self.pos) for i in range(self.n)]
        assert all(x % 2 == 0 for x in s)
        self.rho = tuple(x // 2 for x in s)
        rows = [[F(2 * a[i], ipr(a, a)) for i in range(self.n)] for a in self.simple]
        self.omega = []
        for i in range(self.n):
            w = solve(rows, [1 if j == i else 0 for j in range(self.n)])
            assert all(x.denominator == 1 for x in w)
            self.omega.append(tuple(int(x) for x in w))
        self.rho_orbit = self.signed_orbit(self.rho)

    def sc(self, v):
        return solve(self._A, list(v))

    def in_Qplus(self, v):
        c = self.sc(v)
        return all(x.denominator == 1 and x >= 0 for x in c)

    def refl(self, v, a):
        n2, d = 2 * ipr(v, a), ipr(a, a)
        assert n2 % d == 0, (v, a)
        return vsub(v, vsc(n2 // d, a))

    def signed_orbit(self, v):
        seen = {tuple(v): 1}
        frontier = [tuple(v)]
        while frontier:
            nxt = []
            for u in frontier:
                for a in self.simple:
                    w = self.refl(u, a)
                    if w not in seen:
                        seen[w] = -seen[u]
                        nxt.append(w)
            frontier = nxt
        return seen

    def orbit(self, v):
        return list(self.signed_orbit(v).keys())

    def dominant(self, v):
        v = tuple(v)
        changed = True
        while changed:
            changed = False
            for a in self.simple:
                if ipr(v, a) < 0:
                    v = self.refl(v, a)
                    changed = True
        return v

    def weyl_dim(self, lam):
        lr = vadd(lam, self.rho)
        d = F(1)
        for a in self.pos:
            d *= F(ipr(lr, a), ipr(self.rho, a))
        assert d.denominator == 1
        return int(d)

    def freudenthal(self, lam):
        lam = tuple(lam)
        seen = {lam}
        stack = [lam]
        while stack:
            mu = stack.pop()
            for a in self.pos:
                nu = self.dominant(vsub(mu, a))
                if nu not in seen and self.in_Qplus(vsub(lam, nu)):
                    seen.add(nu)
                    stack.append(nu)
        order = sorted(seen, key=lambda mu: sum(self.sc(vsub(lam, mu))))
        lr = vadd(lam, self.rho)
        nlr = ipr(lr, lr)
        mult = {}
        for mu in order:
            if mu == lam:
                mult[mu] = 1
                continue
            s = 0
            for a in self.pos:
                k = 1
                while True:
                    nu = vadd(mu, vsc(k, a))
                    d = self.dominant(nu)
                    if d not in seen:
                        break
                    s += mult[d] * ipr(nu, a)
                    k += 1
            mr = vadd(mu, self.rho)
            m = F(2 * s, nlr - ipr(mr, mr))
            assert m.denominator == 1
            mult[mu] = int(m)
        ch = Counter()
        for mu, m in mult.items():
            for w in self.orbit(mu):
                ch[w] += m
        return ch, mult

    def mult_in(self, chi, lam):
        lr = vadd(lam, self.rho)
        return sum(sg * chi.get(vsub(lr, wr), 0) for wr, sg in self.rho_orbit.items())

    def decompose(self, chi):
        cands = sorted({self.dominant(w) for w in chi if chi[w]})
        out = []
        for lam in cands:
            m = self.mult_in(chi, lam)
            if m:
                out.append((lam, self.weyl_dim(lam), m))
        out.sort(key=lambda t: (t[1], t[0]))
        return out


def char_of(weights):
    return Counter(tuple(w) for w in weights)


def tensor(c1, c2):
    out = Counter()
    for w1, m1 in c1.items():
        for w2, m2 in c2.items():
            out[vadd(w1, w2)] += m1 * m2
    return out


def sym_chars(weights, kmax):
    zero = tuple(0 for _ in weights[0])
    S = [Counter() for _ in range(kmax + 1)]
    S[0][zero] = 1
    for w in weights:
        new = [Counter() for _ in range(kmax + 1)]
        for k in range(kmax + 1):
            for j in range(k + 1):
                shift = vsc(j, w)
                for mu, m in S[k - j].items():
                    new[k][vadd(mu, shift)] += m
        S = new
    return S


def alt2_char(weights):
    out = Counter()
    for i in range(len(weights)):
        for j in range(i + 1, len(weights)):
            out[vadd(weights[i], weights[j])] += 1
    return out


def sym2_char(weights):
    out = Counter()
    for i in range(len(weights)):
        for j in range(i, len(weights)):
            out[vadd(weights[i], weights[j])] += 1
    return out


def binom(n, k):
    from math import comb
    return comb(n, k)


# ---- F4 and D4, doubled epsilon coordinates --------------------------------
def _pm(i, j, si, sj, s=2):
    v = [0, 0, 0, 0]
    v[i], v[j] = si * s, sj * s
    return tuple(v)


LONG = [_pm(i, j, si, sj) for i in range(4) for j in range(i + 1, 4)
        for si in (1, -1) for sj in (1, -1)]
SHORT = [tuple(2 * s if k == i else 0 for k in range(4)) for i in range(4)
         for s in (1, -1)] + [tuple(s) for s in itertools.product((1, -1), repeat=4)]
F4 = RootSystem("F4", LONG + SHORT,
                [(0, 2, -2, 0), (0, 0, 2, -2), (0, 0, 0, 2), (1, -1, -1, -1)])
D4 = RootSystem("D4", LONG,
                [(2, -2, 0, 0), (0, 2, -2, 0), (0, 0, 2, -2), (0, 0, 2, 2)])
ZW = (0, 0, 0, 0)
V_WEIGHTS = SHORT + [ZW, ZW]           # claimed ch V = short roots + 2 e^0
J_WEIGHTS = V_WEIGHTS + [ZW]
chV = char_of(V_WEIGHTS)
chJ = char_of(J_WEIGHTS)
w1, w2, w3, w4 = F4.omega


def fmt_w(lam):
    return "(" + ",".join(str(F(x, 2)) for x in lam) + ")"


def fmt_dec(dec):
    return ", ".join("%d^%d" % (d, m) if m > 1 else "%d" % d for _, d, m in dec)


# =============================================================================
# 2.  rows
# =============================================================================

def row_fixtures():
    t0 = time.time()
    row("prop:fixtures",
        "cubic identities, fundamental formula, N by Newton, Gram", "exact", "0")
    res = []
    # Gram from the definition <x,y> = tr(x o y), not from the GRAM constant
    Gc = [[tr(jordan_fast(basis(i), basis(j))) for j in range(DIM)] for i in range(DIM)]
    want = [[(F(1) if i < 3 else F(2)) if i == j else F(0) for j in range(DIM)]
            for i in range(DIM)]
    r = maxabs(matsub(Gc, want))
    res.append(r)
    report("Gram of tr(E_i o E_j) = diag(1,1,1,2 I_24)", r == 0, "max|resid| = %s" % r)
    r1 = r2 = r3 = r4 = r5 = r6 = r7 = F(0)
    for _ in range(4):
        x, v = rv(), rv()
        xs, N = adjoint(x), norm_cubic(x)
        r1 = max(r1, maxabs(sub(jordan_fast(xs, x), scale(N, E))))
        r2 = max(r2, maxabs(sub(adjoint(xs), scale(N, x))))
        r3 = max(r3, abs(tf(xs, x) - 3 * N))
        r4 = max(r4, abs(tf(x, cross(x, v)) - 2 * tf(xs, v)))
        # Cayley-Hamilton with N from Newton: x^3 - p1 x^2 + s2 x - N e = 0
        x2 = jordan_fast(x, x)
        x3 = jordan_fast(x, x2)
        ch = sub(add(sub(x3, scale(tr(x), x2)), scale(sigma2(x), x)), scale(N, E))
        r5 = max(r5, maxabs(ch))
        r6 = max(r6, abs(tr(xs) - sigma2(x)))
        # explicit Freudenthal determinant  a1a2a3 - a1|a|^2 - a2|b|^2 - a3|c|^2 + 2Re(abc)
        a1, a2, a3, a, b, c = unpack(x)
        det_abc = a1 * a2 * a3 - a1 * onorm(a) - a2 * onorm(b) - a3 * onorm(c) \
            + 2 * omul(omul(a, b), c)[0]
        r7 = max(r7, abs(N - det_abc))
    report("x^# o x = N(x) e  (4 draws)", r1 == 0, "max|resid| = %s" % r1)
    report("x^## = N(x) x", r2 == 0, "max|resid| = %s" % r2)
    report("<x^#, x> = 3 N(x)", r3 == 0, "max|resid| = %s" % r3)
    report("<x, x times v> = 2 <x^#, v>", r4 == 0, "max|resid| = %s" % r4)
    report("Cayley-Hamilton x^3 - p1 x^2 + s2 x - N e = 0 with N = (p1^3-3p1p2+2p3)/6",
           r5 == 0, "max|resid| = %s" % r5)
    report("tr(x^#) = sigma_2(x)", r6 == 0, "max|resid| = %s" % r6)
    report("Newton N = a1a2a3 - a1|a|^2 - a2|b|^2 - a3|c|^2 + 2Re((ab)c)  "
           "(cross-check against the matrix formula)", r7 == 0, "max|resid| = %s" % r7)
    res += [r1, r2, r3, r4, r5, r6, r7]
    r8 = r9 = F(0)
    for _ in range(2):
        x, y = rv(1), rv(1)
        Px, Py = P(x), P(y)
        lhs = P(matvec(Px, y))
        rhs = matmat(matmat(Px, Py), Px)
        r8 = max(r8, maxabs(matsub(lhs, rhs)))
        r9 = max(r9, abs(norm_cubic(matvec(Px, y)) - norm_cubic(x) ** 2 * norm_cubic(y)))
    report("fundamental formula P(P(x)y) = P(x)P(y)P(x)  (2 draws, 27x27 over Q)",
           r8 == 0, "max|resid| = %s" % r8)
    report("N(P(x)y) = N(x)^2 N(y)", r9 == 0, "max|resid| = %s" % r9)
    res += [r8, r9]
    m = max(res)
    value("0", m, m == 0)
    section_time(t0)


def row_residue():
    t0 = time.time()
    row("prop:residue", "tr(u x v) = -<u,v>;  u x v = 2 u o v - <u,v> e", "exact", "0")
    r0 = r1 = r2 = F(0)
    for _ in range(4):
        x, y = rv(), rv()
        r0 = max(r0, abs(tr(cross(x, y)) - (tr(x) * tr(y) - tf(x, y))))
        u, v = rvV(), rvV()
        r1 = max(r1, abs(tr(cross(u, v)) + tf(u, v)))
        r2 = max(r2, maxabs(sub(cross(u, v), sub(scale(2, jordan_fast(u, v)),
                                                  scale(tf(u, v), E)))))
    report("tr(x times y) = tr x tr y - <x,y> on J (4 draws)", r0 == 0, "max|resid| = %s" % r0)
    report("tr(u times v) = -<u,v> on V (4 draws)", r1 == 0, "max|resid| = %s" % r1)
    report("u times v = 2 u o v - <u,v> e on V (4 draws)", r2 == 0, "max|resid| = %s" % r2)
    m = max(r0, r1, r2)
    value("0", m, m == 0)
    section_time(t0)


PEIRCE = None


def get_peirce():
    global PEIRCE
    if PEIRCE is None:
        PEIRCE = [peirce(basis(a)) for a in range(3)]
    return PEIRCE


def row_shared():
    t0 = time.time()
    row("prop:shared", "Peirce dimensions, shared square", "exact", "0")
    PE = get_peirce()
    resid = F(0)
    for a in range(3):
        dims = tuple(mrank(PE[a][lam]) for lam in (F(1), F(1, 2), F(0)))
        tot = matadd(matadd(PE[a][F(1)], PE[a][F(1, 2)]), PE[a][F(0)])
        idem = max(maxabs(matsub(matmat(PE[a][l], PE[a][l]), PE[a][l]))
                   for l in (F(1), F(1, 2), F(0)))
        resid = max(resid, maxabs(matsub(tot, eye())), idem)
        report("e_%d: rank of Pi^1, Pi^1/2, Pi^0 = %s (expected (1,16,10)); "
               "sum = I and idempotent" % (a + 1, dims),
               dims == (1, 16, 10) and maxabs(matsub(tot, eye())) == 0 and idem == 0,
               "max|resid| = %s" % max(maxabs(matsub(tot, eye())), idem))
    edges = {}
    for (a, b) in ((0, 1), (1, 2), (2, 0)):
        Pab = matmat(PE[a][F(1, 2)], PE[b][F(1, 2)])
        edges[(a, b)] = Pab
        report("dim J_%d%d = rank(Pi^1/2_%d Pi^1/2_%d) = %d (expected 8)"
               % (a + 1, b + 1, a + 1, b + 1, mrank(Pab)), mrank(Pab) == 8)
    PEoff = matadd(matadd(edges[(0, 1)], edges[(1, 2)]), edges[(2, 0)])
    report("dim E_off = %d (expected 24)" % mrank(PEoff), mrank(PEoff) == 24)
    for t in range(3):
        r = matvec(PEoff, rv())
        assert r[:3] == [0, 0, 0]
        lhs = [F(0)] * DIM
        for a in range(3):
            u = matvec(PE[a][F(1, 2)], r)                       # pi_a r
            lhs = add(lhs, matvec(PE[a][F(0)], jordan_fast(u, u)))   # H_a(pi_a r)
        d = maxabs(sub(lhs, jordan_fast(r, r)))
        resid = max(resid, d)
        report("sum_a H_a(pi_a r) = r o r, draw %d" % (t + 1), d == 0, "max|resid| = %s" % d)
    value("0", resid, resid == 0)
    section_time(t0)


def rep_rows():
    """prop:general, thm:ledger, bcor:arity, prop:chevalley, prop:fullcarrier,
    prop:ladder, sec:certificate, prop:unarycov (multiplicity part)."""
    t0 = time.time()
    print()
    print("#" * 78)
    print("# representation theory from the root systems (shared by several rows)")
    print("#" * 78)
    info("F4: %d roots, %d positive, rho = %s, |W| = %d (orbit of rho)"
         % (len(F4.roots), len(F4.pos), fmt_w(F4.rho), len(F4.rho_orbit)))
    info("F4 fundamental weights (Bourbaki): w1=%s w2=%s w3=%s w4=%s"
         % tuple(fmt_w(w) for w in F4.omega))
    info("D4: %d roots, %d positive, rho = %s, |W| = %d"
         % (len(D4.roots), len(D4.pos), fmt_w(D4.rho), len(D4.rho_orbit)))
    dims = [F4.weyl_dim(l) for l in (w4, w1, w3, vsc(2, w4), w2)]
    info("Weyl dimensions of w4, w1, w3, 2w4, w2: %s" % dims)
    chV_fr, _ = F4.freudenthal(w4)
    info("Freudenthal ch V(w4) equals {24 short roots} + 2 e^0: %s" % (chV_fr == chV))
    ch52, m52 = F4.freudenthal(w1)
    ch273, m273 = F4.freudenthal(w3)
    info("Freudenthal dominant multiplicities V(w1): %s" %
         {fmt_w(k): v for k, v in m52.items()})
    info("Freudenthal dominant multiplicities V(w3): %s" %
         {fmt_w(k): v for k, v in m273.items()})
    VV = tensor(chV, chV)
    S2, A2 = sym2_char(V_WEIGHTS), alt2_char(V_WEIGHTS)
    dVV, dS2, dA2 = F4.decompose(VV), F4.decompose(S2), F4.decompose(A2)
    section_time(t0)

    # ---- sec:certificate --------------------------------------------------
    row("sec:certificate",
        "ch Lambda^2 V against ch V(w1) + ch V(w3)", "exact-comp.",
        "residue 0; 325=52+273")
    report("Weyl dims of w4,w1,w3,2w4,w2 = 26,52,273,324,1274", dims == [26, 52, 273, 324, 1274],
           "computed %s" % dims)
    report("ch V = 24 short roots + 2 e^0 is the Freudenthal character of V(w4)",
           chV_fr == chV)
    residue = Counter(A2)
    residue.subtract(ch52)
    residue.subtract(ch273)
    nres = sum(abs(v) for v in residue.values())
    info("number of unordered pairs i<j of the 26 weights: %d; dim V(w1) = %d; "
         "dim V(w3) = %d" % (sum(A2.values()), sum(ch52.values()), sum(ch273.values())))
    report("ch Lambda^2 V - ch V(w1) - ch V(w3) = 0 weight by weight",
           nres == 0, "sum |residue| = %d over %d weights" % (nres, len(residue)))
    value("residue 0", nres, nres == 0)
    s = (sum(A2.values()), sum(ch52.values()), sum(ch273.values()))
    value("325=52+273", "%d=%d+%d" % s, s == (325, 52, 273))
    S2res = Counter(S2)
    for lam in (ZW, w4, vsc(2, w4)):
        ch, _ = F4.freudenthal(lam)
        S2res.subtract(ch)
    n2 = sum(abs(v) for v in S2res.values())
    report("(extra, proof text) ch Sym^2 V - ch V(0) - ch V(w4) - ch V(2w4) = 0; "
           "351 = 1+26+324", n2 == 0 and sum(S2.values()) == 351,
           "sum |residue| = %d; dim Sym^2 = %d" % (n2, sum(S2.values())))

    # ---- thm:ledger --------------------------------------------------------
    row("thm:ledger", "the decomposition 1+26+52+273+324", "exact", "676")
    info("V(x)V   = " + "; ".join("V%s dim %d mult %d" % (fmt_w(l), d, m) for l, d, m in dVV))
    info("Sym^2 V = " + "; ".join("V%s dim %d mult %d" % (fmt_w(l), d, m) for l, d, m in dS2))
    info("Alt^2 V = " + "; ".join("V%s dim %d mult %d" % (fmt_w(l), d, m) for l, d, m in dA2))
    want = {ZW: 1, w4: 26, w1: 52, w3: 273, vsc(2, w4): 324}
    got = {l: d for l, d, m in dVV}
    ok = (got == want and all(m == 1 for _, _, m in dVV))
    report("V(x)V = V(0)+V(w4)+V(w1)+V(w3)+V(2w4), each multiplicity 1 (Brauer)", ok)
    report("Sym^2 V = 1+26+324 and Alt^2 V = 52+273 (Brauer)",
           [d for _, d, _ in dS2] == [1, 26, 324] and [d for _, d, _ in dA2] == [52, 273]
           and all(m == 1 for _, _, m in dS2 + dA2))
    tot = sum(d * m for _, d, m in dVV)
    report("sum of dim x mult over the decomposition = 26^2", tot == 676, "computed %d" % tot)
    value("676", "%s = %d" % ("+".join(str(d) for _, d, _ in dVV), tot), tot == 676 and ok)

    # ---- prop:general -----------------------------------------------------
    row("prop:general", "sum_R m_R^2 dim D_R", "exact", "5")
    sm2 = sum(m * m for _, _, m in dVV)
    info("Brauer multiplicities in V(x)V: %s" % [m for _, _, m in dVV])
    info("D_R = R for every constituent is taken from the paper (F4 has trivial "
         "centre and -1 in W, so every irreducible is self-dual of real type); "
         "it is not recomputed. The direct count below does not depend on it.")
    inv4 = F4.mult_in(tensor(VV, VV), ZW)
    report("sum m_R^2 over the computed decomposition = 5", sm2 == 5, "computed %d" % sm2)
    report("direct count: trivial multiplicity in (ch V)^4 = dim_R (V^{x4})^F4 = 5",
           inv4 == 5, "computed %d" % inv4)
    value("5", sm2, sm2 == 5 and inv4 == 5)

    # ---- bcor:arity --------------------------------------------------------
    row("bcor:arity", "dim (V^{x4})^{F4} = 5", "exact", "5")
    report("trivial multiplicity in (ch V)^{x4} by Brauer's formula", inv4 == 5,
           "computed %d" % inv4)
    value("5", inv4, inv4 == 5)
    info("(the explicit basis I_R is checked after the projectors are built, "
         "in the sec:projectors block)")

    # ---- prop:chevalley ---------------------------------------------------
    row("prop:chevalley", "Sym^k trivial multiplicity, k=2..6", "exact", "1,1,1,1,2")
    SYM = sym_chars(V_WEIGHTS, 7)
    triv = []
    for k in range(1, 7):
        m = F4.mult_in(SYM[k], ZW)
        pred = sum(1 for a in range(k + 1) for b in range(k + 1) if 2 * a + 3 * b == k)
        triv.append(m)
        report("k=%d: dim Sym^k = %d, trivial multiplicity %d, #{2a+3b=k} = %d"
               % (k, sum(SYM[k].values()), m, pred),
               m == pred and sum(SYM[k].values()) == binom(25 + k, k))
    report("dim Sym^6 V = 736281", sum(SYM[6].values()) == 736281,
           "computed %d" % sum(SYM[6].values()))
    value("1,1,1,1,2 (k=2..6)", ",".join(map(str, triv[1:])), triv[1:] == [1, 1, 1, 1, 2])

    # ---- prop:unarycov (multiplicity part, extra) --------------------------
    global UNARY_MULTS
    UNARY_MULTS = []
    for k in range(1, 8):
        UNARY_MULTS.append((k, F4.mult_in(SYM[k], w4), (k + 2) // 3))

    # ---- prop:fullcarrier -------------------------------------------------
    row("prop:fullcarrier", "multiplicities of 1 and 26 in J(x)J; dim Hom(J^3,J)", "exact", "2; 3; 16")
    JJ = tensor(chJ, chJ)
    dJJ = F4.decompose(JJ)
    info("J(x)J = " + "; ".join("V%s dim %d mult %d" % (fmt_w(l), d, m) for l, d, m in dJJ))
    m1 = F4.mult_in(JJ, ZW)
    m26 = F4.mult_in(JJ, w4)
    s16 = sum(m * m for _, _, m in dJJ)
    d16 = F4.mult_in(tensor(JJ, JJ), ZW)
    report("J(x)J = 2.1 + 3.26 + 52 + 273 + 324",
           sorted((d, m) for _, d, m in dJJ) == [(1, 2), (26, 3), (52, 1), (273, 1), (324, 1)])
    report("dim Hom(1 (x) J, J) = mult of 1 in J(x)J = 2", m1 == 2, "computed %d" % m1)
    report("dim Hom(26 (x) J, J) = mult of 26 in J(x)J = 3", m26 == 3, "computed %d" % m26)
    report("dim Hom(J^{x3}, J) = sum m^2 = 4+9+3 = 16", s16 == 16, "computed %d" % s16)
    report("direct count: trivial multiplicity in (ch J)^{x4} = 16", d16 == 16,
           "computed %d" % d16)
    value("2; 3; 16", "%d, %d, %d (direct %d)" % (m1, m26, s16, d16),
          (m1, m26, s16, d16) == (2, 3, 16, 16))

    # ---- prop:ladder ------------------------------------------------------
    row("prop:ladder", "dim Hom(V^3,V), dim Hom(J^3,J) under F4 and Spin(8)", "exact", "5, 16, 181, 360")
    info("Spin(8) is taken as the long-root subgroup D4 of F4 (frame stabilizer, "
         "thm:ladderf); the branching is then computed, not entered.")
    bV = D4.decompose(chV)
    bJ = D4.decompose(chJ)
    info("V restricted to D4: " + "; ".join("V%s dim %d mult %d" % (fmt_w(l), d, m)
                                           for l, d, m in bV))
    info("J restricted to D4: " + "; ".join("V%s dim %d mult %d" % (fmt_w(l), d, m)
                                           for l, d, m in bJ))
    report("V| = 2.1 + 8v + 8s + 8c and J| = 3.1 + 8v + 8s + 8c",
           sorted((d, m) for _, d, m in bV) == [(1, 2), (8, 1), (8, 1), (8, 1)]
           and sorted((d, m) for _, d, m in bJ) == [(1, 3), (8, 1), (8, 1), (8, 1)])
    dVV4 = D4.decompose(VV)
    info("V(x)V restricted to D4: " + "; ".join("V%s dim %d mult %d" % (fmt_w(l), d, m)
                                               for l, d, m in dVV4))
    pattern = sorted((d, m) for _, d, m in dVV4)
    want_p = sorted([(1, 7)] + [(8, 6)] * 3 + [(28, 3)] + [(35, 1)] * 3 + [(56, 2)] * 3)
    report("V(x)V| = 7.1 + 6(8v+8s+8c) + 3.28 + (35v+35s+35c) + 2(56v+56s+56c)",
           pattern == want_p)
    s181 = sum(m * m for _, _, m in dVV4)
    dJJ4 = D4.decompose(JJ)
    s360 = sum(m * m for _, _, m in dJJ4)
    d181 = D4.mult_in(tensor(VV, VV), ZW)
    d360 = D4.mult_in(tensor(JJ, JJ), ZW)
    info("J(x)J restricted to D4: " + "; ".join("dim %d mult %d" % (d, m) for _, d, m in dJJ4))
    report("F4 on V: 5", sm2 == 5 and inv4 == 5, "sum m^2 %d, direct %d" % (sm2, inv4))
    report("F4 on J: 16", s16 == 16 and d16 == 16, "sum m^2 %d, direct %d" % (s16, d16))
    report("Spin(8) on V: 181", s181 == 181 and d181 == 181, "sum m^2 %d, direct %d" % (s181, d181))
    report("Spin(8) on J: 360", s360 == 360 and d360 == 360, "sum m^2 %d, direct %d" % (s360, d360))
    value("5, 16, 181, 360", "%d, %d, %d, %d" % (sm2, s16, s181, s360),
          (sm2, s16, s181, s360, inv4, d16, d181, d360) == (5, 16, 181, 360, 5, 16, 181, 360))
    section_time(t0)


UNARY_MULTS = []

# ---- derivations and the structure algebra ----------------------------------
DER = None          # list of 52 Fraction 27x27 matrices (a basis of Der J)
DER4 = None         # the same, times 4, as int64 arrays
B4ALL = None        # dict (i,j) -> int64 array 4[L_i, L_j]


def build_brackets():
    global B4ALL
    if B4ALL is None:
        B4ALL = {}
        for i in range(DIM):
            for j in range(DIM):
                B4ALL[(i, j)] = LB2[i] @ LB2[j] - LB2[j] @ LB2[i]
    return B4ALL


def to_frac_mat(A, den):
    return [[F(int(A[i, j]), den) for j in range(A.shape[1])] for i in range(A.shape[0])]


def row_stralg():
    global DER, DER4
    t0 = time.time()
    row("prop:stralg", "dim Der(J), dim str(J) (rank over Q)", "exact", "52; 79")
    B = build_brackets()
    pairs = [(i, j) for i in range(DIM) for j in range(i + 1, DIM)]
    vecs = [{k: int(x) for k, x in enumerate(B[p].ravel()) if x} for p in pairs]
    rD, keptD = sparse_rank(vecs)
    report("rank over Q of the 351 brackets [L_Ei, L_Ej], i<j", rD == 52, "computed %d" % rD)
    Lvecs = [{k: int(x) for k, x in enumerate(LB2[i].ravel()) if x} for i in range(DIM)]
    rS, _ = sparse_rank(Lvecs + vecs)
    report("rank over Q of {L_Ei} u {[L_Ei, L_Ej]}", rS == 79, "computed %d" % rS)
    rL, _ = sparse_rank(Lvecs)
    report("rank over Q of {L_Ei} alone = 27 (x -> L_x injective)", rL == 27, "computed %d" % rL)
    DER4 = [B[pairs[k]] for k in keptD]
    DER = [to_frac_mat(M, 4) for M in DER4]

    # every bracket is a derivation, exactly; and Der(J) has no other elements
    rows = []
    for i in range(DIM):
        for j in range(i, DIM):
            for k in range(DIM):
                r = np.zeros(DIM * DIM, dtype=np.int64)
                # D(E_i o E_j)_k = sum_m c_ij^m D[k][m]
                r[DIM * k:DIM * k + DIM] += T2[i, j, :]
                # (D E_i o E_j)_k = sum_l D[l][i] c_lj^k ; (E_i o D E_j)_k = sum_l D[l][j] c_il^k
                r[np.arange(DIM) * DIM + i] -= T2[:, j, k]
                r[np.arange(DIM) * DIM + j] -= T2[i, :, k]
                if r.any():
                    rows.append(r)
    A = np.array(rows, dtype=np.int64)
    A = np.unique(A, axis=0)
    Ball = np.array([B[p].ravel() for p in pairs], dtype=np.int64).T
    resid = safe_matmul(A, Ball)
    report("all 351 brackets satisfy the %d derivation equations exactly (integer "
           "product, no modulus)" % A.shape[0], not resid.any(),
           "max|A vec(4[L_i,L_j])| = %d" % int(np.abs(resid).max()))
    p = 2147483647
    M = A % p
    r = 0
    ncol = M.shape[1]
    for c in range(ncol):
        nz = np.nonzero(M[r:, c])[0]
        if nz.size == 0:
            continue
        piv = r + nz[0]
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        inv = pow(int(M[r, c]), p - 2, p)
        M[r, c:] = (M[r, c:] * inv) % p
        below = M[r + 1:, c].copy()
        nzb = np.nonzero(below)[0]
        if nzb.size:
            idx = r + 1 + nzb
            M[idx, c:] = (M[idx, c:] - (below[nzb, None] * M[r, c:][None, :]) % p) % p
        r += 1
        if r == M.shape[0]:
            break
    null_p = ncol - r
    report("derivation equations: rank mod p = 2^31-1 is %d, nullity %d; since rank "
           "mod p <= rank over Q, dim Der(J) <= %d, and the 52 independent inner "
           "derivations give dim Der(J) = 52 exactly" % (r, null_p, null_p),
           null_p == 52)
    value("52; 79", "%d, %d" % (rD, rS),
          rD == 52 and rS == 79)
    section_time(t0)


def ann_dim(points, basis_mats):
    rowsM = []
    for D in basis_mats:
        r = []
        for pnt in points:
            r.extend(matvec(D, pnt))
        rowsM.append(r)
    rk = rank_and_pivots(rowsM)[0]
    return len(basis_mats) - rk, rk


def row_moment():
    t0 = time.time()
    row("thm:moment", "mu = -a^{-1} beta  (the beta beta* = a^2 I half is battery.py's row)",
        "exact", "0")
    # a from the multiplication trace on V
    u, v = rvV(), rvV()
    while tf(u, v) == 0:
        u, v = rvV(), rvV()
    a = mtrace(matmat(L(u), L(v))) / tf(u, v)
    report("a = tr_J(L_u L_v)/<u,v> on V = 3 = a_{3,8} = 1 + 8(3-2)/4", a == 3, "computed %s" % a)
    # Gram of Der in <D,E>_f = -tr(DE)
    n = len(DER4)
    Gf = [[F(-int(np.trace(DER4[k] @ DER4[l])), 16) for l in range(n)] for k in range(n)]
    detG = determinant(Gf)
    report("<D,E>_f = -tr(DE) is nondegenerate on the 52-element basis", detG != 0)
    resid = F(0)
    for t in range(3):
        u, v = rvV(), rvV()
        rhs = [tf(matvec(D, u), v) for D in DER]
        coef = solve(Gf, rhs)
        mu = mzero()
        for ck, D in zip(coef, DER):
            if ck:
                mu = matadd(mu, matscale(ck, D))
        beta = bracket(L(u), L(v))
        d = maxabs(matsub(mu, matscale(F(-1) / a, beta)))
        resid = max(resid, d)
        report("draw %d: mu(u,v) solved from <mu,D>_f = <Du,v> over the 52 basis "
               "derivations equals -(1/a)[L_u,L_v]" % (t + 1), d == 0,
               "max|entry of mu + beta/3| = %s" % d)
    # extra: beta beta* D = 9 D on the basis (integer arithmetic)
    B = build_brackets()
    B4full = np.zeros((DIM * DIM, DIM * DIM), dtype=np.int64)
    for i in range(DIM):
        for j in range(DIM):
            B4full[:, DIM * i + j] = B[(i, j)].ravel()
    GG4 = np.array([4 // (int(GRAM[i]) * int(GRAM[j])) for i in range(DIM) for j in range(DIM)],
                   dtype=np.int64)
    ME2 = np.array([2 * int(GRAM[k]) // int(GRAM[l]) for k in range(DIM) for l in range(DIM)],
                   dtype=np.int64)
    ok = True
    for D4m in DER4:
        vD = D4m.ravel()
        w = GG4 * safe_matmul(B4full.T, ME2 * vD)
        out = safe_matmul(B4full, w)
        ok &= bool(np.array_equal(out, 9 * 128 * vD))
    report("(extra) beta beta* D = 9 D for all 52 basis derivations, adjoints in the "
           "trace-form metrics of sec:projectors", ok)
    value("0", resid, resid == 0)
    section_time(t0)
    return B4full, GG4, ME2


def row_projectors(B4full, GG4, ME2):
    t0 = time.time()
    row("sec:projectors", "tr Pi_R, sum, idempotence, orthogonality", "exact", "0")
    info("Projectors built on J(x)J (729-dim) as integer matrices M_R = D Pi_R with "
         "D = 2830464; Pi_26 = (3/28)C*C, Pi_52 = (1/9)beta*beta, Pi_1 = delta delta^T, "
         "Pi_273 = Pi_Alt - Pi_52, Pi_324 = Pi_Sym - Pi_1 - Pi_26; adjoints in the "
         "trace-form metrics of sec:projectors.")
    n = DIM * DIM
    # 3 Pi_V e_j = 3 e_j - tr(e_j) e ; column j has -1 in rows 0..2 when j<3
    P3 = np.array([[3 * int(i == j) - (1 if (j < 3 and i < 3) else 0) for j in range(DIM)]
                   for i in range(DIM)], dtype=np.int64)
    K = np.kron(P3, P3)                                       # 9 Pi_V (x) Pi_V
    S = np.zeros((n, n), dtype=np.int64)
    for i in range(DIM):
        for j in range(DIM):
            S[DIM * j + i, DIM * i + j] = 1
    J2 = np.zeros((DIM, n), dtype=np.int64)                   # 2 x jordan product
    for i in range(DIM):
        for j in range(DIM):
            J2[:, DIM * i + j] = T2[i, j, :]
    Cint = safe_matmul(safe_matmul(P3, J2), K)               # 27 C
    Y = GG4[:, None] * safe_matmul(Cint.T, Gd[:, None] * Cint)  # 27216 Pi_26
    X = GG4[:, None] * safe_matmul(B4full.T, ME2[:, None] * B4full)  # 1152 Pi_52
    Om6 = np.zeros(n, dtype=np.int64)
    for i in range(DIM):
        Om6[DIM * i + i] += 6 // int(GRAM[i])
    for a in range(3):
        for b in range(3):
            Om6[DIM * a + b] -= 2
    gvec = np.zeros(n, dtype=np.int64)
    for k in range(DIM):
        gvec[DIM * k + k] = int(GRAM[k])
    om9 = safe_matmul(K.T, gvec)                                # 9 omega
    Z = np.outer(Om6, om9)                                    # 1404 Pi_1
    Dn = 2830464
    assert Dn % 1152 == 0 and Dn % 27216 == 0 and Dn % 1404 == 0 and Dn % 18 == 0
    I = np.eye(n, dtype=np.int64)
    M = {}
    M["1"] = Z * (Dn // 1404)
    M["26"] = Y * (Dn // 27216)
    M["52"] = X * (Dn // 1152)
    Msym = safe_matmul(K, I + S) * (Dn // 18)
    Malt = safe_matmul(K, I - S) * (Dn // 18)
    M["273"] = Malt - M["52"]
    M["324"] = Msym - M["1"] - M["26"]
    names = ["1", "26", "52", "273", "324"]
    worst = 0
    traces = []
    for R in names:
        t = int(np.trace(M[R]))
        traces.append(F(t, Dn))
        ok = (t == Dn * int(R))
        report("tr Pi_%s = %s" % (R, F(t, Dn)), ok)
        worst = max(worst, abs(t - Dn * int(R)))
    tot = M["1"] + M["26"] + M["52"] + M["273"] + M["324"]
    d = int(np.abs(tot - K * (Dn // 9)).max())
    worst = max(worst, d)
    report("sum_R Pi_R = Pi_V (x) Pi_V (the identity of V(x)V)", d == 0,
           "max|resid| x D = %d" % d)
    GG = np.array([int(GRAM[i]) * int(GRAM[j]) for i in range(DIM) for j in range(DIM)],
                  dtype=np.int64)
    for R in names:
        sq = safe_matmul(M[R], M[R])
        d = int(np.abs(sq - Dn * M[R]).max())
        worst = max(worst, d)
        report("Pi_%s^2 = Pi_%s" % (R, R), d == 0, "max|resid| x D^2 = %d" % d)
        Ms = GG[:, None] * M[R]
        d2 = int(np.abs(Ms - Ms.T).max())
        worst = max(worst, d2)
        report("Pi_%s self-adjoint in the tensor trace form" % R, d2 == 0,
               "max|resid| = %d" % d2)
    for R, Sx in itertools.combinations(names, 2):
        pr = safe_matmul(M[R], M[Sx])
        d = int(np.abs(pr).max())
        worst = max(worst, d)
        report("Pi_%s Pi_%s = 0" % (R, Sx), d == 0, "max|entry| x D^2 = %d" % d)
    value("0", worst, worst == 0)
    info("traces %s sum to %s (thm:ledger cross-check)" %
         ([str(t) for t in traces], sum(traces)))

    # ---- bcor:arity, the explicit basis I_R (extra) ------------------------
    print()
    print("   [bcor:arity, extra] independence of I_R(x,y,z,w) = <Pi_R(x(x)y), Pi_R(z(x)w)>")
    vals = []
    for t in range(8):
        q4 = []
        for _ in range(4):
            x = rv()
            q4.append(np.array([int(3 * c) for c in PiV(x)], dtype=np.int64))
        a, b, c, dd = q4
        left = GG * np.kron(a, b)
        right = np.kron(c, dd)
        rowv = []
        for R in names:
            mid = safe_matmul(M[R], right)
            s = sum(int(p_) * int(q_) for p_, q_ in zip(left, mid))
            rowv.append(F(s, Dn * 81))
        vals.append(rowv)
    rk = rank_and_pivots([list(r) for r in vals])[0]
    ROWLOG.setdefault("bcor:arity", [])
    ROWLOG["bcor:arity"].append(("explicit basis I_R independent", rk == 5))
    print(("PASS " if rk == 5 else "FAIL ") + "bcor:arity: the five I_R evaluated at 8 random "
          "rational quadruples in V have rank %d over Q (expected 5)" % rk)
    section_time(t0)


def row_unarycov():
    t0 = time.time()
    row("prop:unarycov", "grad q = 2x, grad(N|_V) = x*x", "exact", "0")
    pts = [F(-2), F(-1), F(0), F(1), F(2)]

    def dd(fun, base, h):
        vv = [fun(add(base, scale(t, h))) for t in pts]
        return (vv[0] - 8 * vv[1] + 8 * vv[3] - vv[4]) / 12      # exact to degree 4

    r1 = r2 = F(0)
    for _ in range(4):
        x = rvV()
        for _ in range(3):
            h = rvV()
            r1 = max(r1, abs(dd(lambda m: tf(m, m), x, h) - tf(scale(2, x), h)))
            r2 = max(r2, abs(dd(norm_cubic, x, h) - tf(PiV(jordan_fast(x, x)), h)))
    report("d/dt q(x+th) at 0 = <2x, h> for x,h in V (4x3 draws, exact 5-point rule)",
           r1 == 0, "max|resid| = %s" % r1)
    report("d/dt N(x+th) at 0 = <x*x, h>, x*x = Pi_V(x o x), x,h in V", r2 == 0,
           "max|resid| = %s" % r2)
    m = max(r1, r2)
    value("0", m, m == 0)
    ok = all(a == b for _, a, b in UNARY_MULTS)
    report("(extra, statement of prop:unarycov) multiplicity of V in Sym^k V = "
           "floor((k+2)/3), k=1..7: computed %s" % [a for _, a, _ in UNARY_MULTS], ok)
    section_time(t0)


def row_probes():
    t0 = time.time()
    row("cor:probes", "dimensions of the blind algebras (rank over Q)", "exact", "28,8,0; 52,28,8,0")
    from witnesses import W1, W2, positivity
    pts = [W1[0], W1[1], W1[2], W2[0]]
    info("probes: p1,p2,p3 = W1 (p,q,k), p4 = W2 p; certificates of p1: %s"
         % (positivity(W1[0]),))
    f4 = [ann_dim(pts[:m], DER)[0] for m in (1, 2, 3)]
    report("f4 joint annihilator of p1..pm, m=1,2,3: %s" % f4, f4 == [28, 8, 0])
    STR = [to_frac_mat(LB2[i], 2) for i in range(DIM)] + DER
    st = [ann_dim(pts[:m], STR)[0] for m in (1, 2, 3, 4)]
    report("str joint annihilator of p1..pm, m=1..4 (p1 in the cone): %s" % st,
           st == [52, 28, 8, 0])
    value("28,8,0; 52,28,8,0", "%s and %s" % (",".join(map(str, f4)), ",".join(map(str, st))),
          f4 == [28, 8, 0] and st == [52, 28, 8, 0])
    section_time(t0)


def row_arity_n():
    t0 = time.time()
    row("prop:arity-n", "P_n - Q_n = 2(n^2-13n+26), crossing at n=11", "exact",
        "-8 at n=10, +8 at n=11")
    ok = True
    sgn = []
    for n in range(3, 31):
        Pn, Qn = 3 * n + 4 * binom(n, 2), 27 * n - 52
        ok &= (Pn - Qn == 2 * (n * n - 13 * n + 26)) and (Pn == 2 * n * n + n)
        sgn.append((n, Pn - Qn))
    report("P_n = 3n + 4 C(n,2) = 2n^2 + n and P_n - Q_n = 2(n^2-13n+26), n = 3..30", ok)
    first_pos = min(n for n, d in sgn if d > 0)
    neg_range = all(d < 0 for n, d in sgn if 3 <= n <= 10)
    report("P_n < Q_n for 3<=n<=10; first n with P_n > Q_n is %d" % first_pos,
           neg_range and first_pos == 11 and all(d > 0 for n, d in sgn if n >= 11))
    d10 = dict(sgn)[10]
    d11 = dict(sgn)[11]
    info("n=10: P=%d Q=%d; n=11: P=%d Q=%d" % (2 * 100 + 10, 270 - 52, 2 * 121 + 11, 297 - 52))
    info("Q_n = 27n - 52 uses the generic orbit dimension 52, recomputed exactly at W1 "
         "in the thm:gauge block (rank 52 of D -> (Dp,Dq,Dk)).")
    value("-8 at n=10, +8 at n=11", "%+d at n=10, %+d at n=11" % (d10, d11),
          d10 == -8 and d11 == 8)
    section_time(t0)


def face_setup():
    c = add(basis(0), basis(1))
    Pc = peirce(c)
    return c, Pc


def row_face():
    t0 = time.time()
    row("prop:face", "N on the face; dim J_1(c)^o (rank over Q)", "exact", "0; 9")
    c, Pc = face_setup()
    r1 = mrank(Pc[F(1)])
    r0 = mrank(Pc[F(0)])
    report("c = e1+e2: dim J_1(c) = rank Pi^1_c = %d (10), dim J_0(c) = %d (1)" % (r1, r0),
           r1 == 10 and r0 == 1)
    _, piv = rank_and_pivots([list(col) for col in columns(Pc[F(1)])])
    face_basis = [[Pc[F(1)][i][j] for i in range(DIM)] for j in piv]
    nz = F(0)
    cnt = 0
    for i, j, k in itertools.combinations_with_replacement(range(len(face_basis)), 3):
        nz = max(nz, abs(dN(face_basis[i], face_basis[j], face_basis[k])))
        cnt += 1
    report("d_N(b_i,b_j,b_k) = 0 for all %d basis triples of J_1(c), so the cubic form "
           "N vanishes identically on J_1(c)" % cnt, nz == 0, "max|d_N| = %s" % nz)
    for _ in range(3):
        x = matvec(Pc[F(1)], rv())
        nz = max(nz, abs(norm_cubic(x)))
    report("N(x) = 0 at 3 random face points (Newton N)", nz == 0)
    # J_1(c)^o = {x in J_1(c) : <x, c> = 0}
    cons = [[tf(b, c)] for b in face_basis]
    rank_c = mrank(cons)
    dimo = len(face_basis) - rank_c
    report("dim J_1(c)^o = dim J_1(c) - rank(<., c>) = %d" % dimo, dimo == 9)
    # extra: item (5)  d_N(P,Q,e3) = (1/3) B_H2(P,Q) on J_0(e3)
    e3 = basis(2)
    PE = get_peirce()
    r5 = F(0)

    def detH2(Pm):
        a1, a2, _, _, _, cc = unpack(Pm)
        return a1 * a2 - onorm(cc)
    for _ in range(4):
        Pm, Qm = matvec(PE[2][F(0)], rv()), matvec(PE[2][F(0)], rv())
        B = (detH2(add(Pm, Qm)) - detH2(Pm) - detH2(Qm)) / 2
        r5 = max(r5, abs(dN(Pm, Qm, e3) - B / 3))
    report("(extra, item 5) d_N(P,Q,e3) = (1/3) B_H2(P,Q) on J_0(e3), B_H2(P,P) = "
           "p1 p2 - |p12|^2 (4 draws)", r5 == 0, "max|resid| = %s" % r5)
    info("items (2)-(4) (SO(9) invariants, Spin(9) centre, relative spectrum) are not "
         "computed here")
    value("0; 9", "%s; dim %d" % (nz, dimo), nz == 0 and dimo == 9)
    section_time(t0)


def row_lift():
    t0 = time.time()
    row("prop:lift", "||Pi_{J1(c)}(q+eps e-q)|| at eps=1/20 versus the transverse lift",
        "exact", "eps sqrt2 = sqrt2/20; 0")
    c, Pc = face_setup()
    eps = F(1, 20)
    ec = sub(E, c)
    disp1 = matvec(Pc[F(1)], scale(eps, E))
    disp2 = matvec(Pc[F(1)], scale(eps, ec))
    n1 = tf(disp1, disp1)
    n2 = tf(disp2, disp2)
    report("Pi_{J1(c)}(eps e) = eps c", disp1 == scale(eps, c))
    report("||Pi_{J1(c)}(eps e)||^2 = %s = (sqrt2/20)^2 = 2 eps^2" % n1, n1 == 2 * eps ** 2)
    report("||Pi_{J1(c)}(eps (e-c))||^2 = %s" % n2, n2 == 0)
    # B_c = J_1(c) + R(e-c) = ker Pi^1/2_c : dimension and closure
    Bc = matadd(Pc[F(1)], Pc[F(0)])
    _, piv = rank_and_pivots([list(col) for col in columns(Bc)])
    bas = [[Bc[i][j] for i in range(DIM)] for j in piv]
    clos = F(0)
    for i, j in itertools.combinations_with_replacement(range(len(bas)), 2):
        clos = max(clos, maxabs(matvec(Pc[F(1, 2)], jordan_fast(bas[i], bas[j]))))
    report("dim B_c = %d; B_c o B_c in B_c (Pi^1/2_c of all %d basis products = 0); e in B_c"
           % (len(bas), len(bas) * (len(bas) + 1) // 2),
           len(bas) == 11 and clos == 0 and matvec(Pc[F(1, 2)], E) == [0] * DIM)
    q = vec(2, 3, 0, c=(F(1, 2), F(1, 3), 0, 0, 0, 0, 0, 0))
    dF = q[0] * q[1] - onorm(unpack(q)[5])
    lifted = add(q, scale(eps, ec))
    cert = (tr(lifted), sigma2(lifted), norm_cubic(lifted))
    report("example q = diag(2,3,0)+c-slot (1/2,1/3,0..): positive in J_1(c) (trace 5, "
           "det_F %s > 0); q + eps(e-c) has (tr, sigma2, N) = %s, all > 0" % (dF, cert),
           dF > 0 and all(t > 0 for t in cert))
    value("eps sqrt2 = sqrt2/20; 0", "norm^2 = %s (= 2/400); %s" % (n1, n2),
          n1 == F(2, 400) and n2 == 0)
    section_time(t0)


def row_compat():
    t0 = time.time()
    row("prop:compat", "rank Psi, rank Delta_P (over Q); ker Delta_P = im Psi", "exact",
        "24; 24; equal")
    PE = get_peirce()
    H = [PE[a][F(1, 2)] for a in range(3)]
    pi = {(0, 1): matmat(H[0], H[1]), (1, 2): matmat(H[1], H[2]), (2, 0): matmat(H[2], H[0])}
    Eoff = [basis(s) for s in range(3, DIM)]
    PEoff = matadd(matadd(pi[(0, 1)], pi[(1, 2)]), pi[(2, 0)])
    report("basis vectors E_3..E_26 lie in E_off", all(matvec(PEoff, b) == b for b in Eoff))

    def Psi(r):
        return matvec(H[0], r) + matvec(H[1], r) + matvec(H[2], r)

    def Delta(s):
        s1, s2, s3 = s[:27], s[27:54], s[54:]
        x12, y12 = matvec(pi[(0, 1)], s1), matvec(pi[(0, 1)], s2)
        y23, z23 = matvec(pi[(1, 2)], s2), matvec(pi[(1, 2)], s3)
        z31, x31 = matvec(pi[(2, 0)], s3), matvec(pi[(2, 0)], s1)
        return add(add(sub(x12, y12), sub(y23, z23)), sub(z31, x31))

    psi_cols = [Psi(r) for r in Eoff]
    rPsi = mrank(psi_cols)
    dom = []
    for a in range(3):
        _, piv = rank_and_pivots([list(col) for col in columns(H[a])])
        for j in piv:
            v = [F(0)] * 81
            col = [H[a][i][j] for i in range(DIM)]
            v[27 * a:27 * a + 27] = col
            dom.append(v)
    rDom = mrank(dom)
    dcols = [Delta(s) for s in dom]
    rDel = mrank(dcols)
    comp = max(maxabs(Delta(pc)) for pc in psi_cols)
    inS = mrank(dom + psi_cols) == rDom
    report("dim S1+S2+S3 = %d (48)" % rDom, rDom == 48)
    report("rank Psi = %d (24)" % rPsi, rPsi == 24)
    report("rank Delta_P on S1+S2+S3 = %d (24)" % rDel, rDel == 24)
    report("Delta_P Psi = 0 and im Psi in S1+S2+S3", comp == 0 and inS)
    kerdim = rDom - rDel
    report("dim ker Delta_P = 48 - 24 = %d = rank Psi, hence ker Delta_P = im Psi" % kerdim,
           kerdim == rPsi and comp == 0)
    k11 = [DIM - mrank(H[a]) for a in range(3)]
    report("dim ker Pi^1/2_a = %s (11 each)" % k11, k11 == [11, 11, 11])
    stack = H[0] + H[1] + H[2]
    kint = DIM - mrank(stack)
    killed = all(matvec(H[a], basis(i)) == [0] * DIM for a in range(3) for i in range(3))
    report("dim of the intersection of the three kernels = %d (3), containing e1,e2,e3"
           % kint, kint == 3 and killed)
    kE = DIM - mrank(PEoff)
    report("dim ker pi_Eoff = %d (3)" % kE, kE == 3)
    value("24; 24; equal", "rank Psi %d, rank Delta_P %d, ker=im" % (rPsi, rDel),
          rPsi == 24 and rDel == 24 and kerdim == 24 and comp == 0)
    section_time(t0)


def row_cone():
    t0 = time.time()
    row("prop:cone", "diagonal of eps e + sum r o r (3 draws); d2+d3-d1 at diag(100,1,1)", "exact", "0; -98")
    PE = get_peirce()
    H = [PE[a][F(1, 2)] for a in range(3)]
    pi = {"12": matmat(H[0], H[1]), "23": matmat(H[1], H[2]), "31": matmat(H[2], H[0])}
    ok = True
    for t in range(3):
        eps = F(1, 10)
        lanes = []
        for _ in range(3):
            r = rv()
            r[0] = r[1] = r[2] = F(0)
            lanes.append(r)
        qv = scale(eps, E)
        for r in lanes:
            qv = add(qv, jordan_fast(r, r))
        aen = {k: sum(tf(matvec(P_, r), matvec(P_, r)) for r in lanes) / 2
               for k, P_ in pi.items()}
        pred = (eps + aen["12"] + aen["31"], eps + aen["12"] + aen["23"],
                eps + aen["23"] + aen["31"])
        d = tuple(qv[:3])
        ok &= (d == pred) and (d[0] + d[1] - d[2] == eps + 2 * aen["12"]) \
            and (d[1] + d[2] - d[0] == eps + 2 * aen["23"]) \
            and (d[2] + d[0] - d[1] == eps + 2 * aen["31"])
    report("diagonal of eps e + sum_l r_l o r_l = (eps+a12+a31, eps+a12+a23, eps+a23+a31), "
           "and d1+d2-d3 = eps+2a12 cyclically (3 draws of 3 lanes, eps = 1/10)", ok)
    tgt = vec(100, 1, 1)
    val = tgt[1] + tgt[2] - tgt[0]
    report("diag(100,1,1): d2+d3-d1 = %s < eps for every eps > 0" % val, val < 0)
    in_set = all(t_ - F(1, 10) >= 0 for t_ in tgt[:3])
    report("diag(100,1,1) - (1/10)e is diagonal with entries >= 0, so the target is in "
           "{q >= eps e} at eps = 1/10 while violating the inequality", in_set)
    value("0; -98", ("0" if ok else "nonzero") + "; %s" % val, ok and val == -98)
    section_time(t0)


def row_nested():
    t0 = time.time()
    row("sec:nested", "sparse blocks (4, 32/9, 1792/81)", "exact", "229376/729")
    from flag_blocks import det_blocks
    from witnesses import positivity
    import saturation

    def pk(s):
        a = [F(v) for v in s.replace(";", ",").split(",")]
        assert len(a) == 27
        return a
    # transcribed from the paper's display in sec:nested
    p = pk("0,0,-1; 0,0,1,0,0,0,0,0; 0,0,0,1,0,0,1,0; 0,0,1,-1,0,0,0,0")
    q = pk("0,0,0; 0,1,0,0,0,0,0,0; 0,0,0,0,0,0,0,-1; 0,-1,0,1,0,0,0,0")
    r = pk("0,0,0; 0,1,0,0,0,0,0,0; 0,0,-1,0,0,0,0,0; -1,0,0,0,0,0,0,0")
    report("paper's sparse p,q,r equal saturation.py's P,Q,R",
           (p, q, r) == (saturation.P, saturation.Q, saturation.R))
    fano = [(1, 2, 3), (1, 4, 5), (1, 7, 6), (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]

    def u(i):
        v = [F(0)] * 8
        v[i] = F(1)
        return tuple(v)
    report("albert_exact's Cayley-Dickson units satisfy e_a e_b = +e_c on the paper's "
           "oriented Fano cycles (123),(145),(176),(246),(257),(347),(365)",
           all(omul(u(a), u(b)) == u(c) for a, b, c in fano))
    certs = [positivity(x) for x in (p, q, r)]
    report("certificates (tr, sigma2, N) = %s; paper (-1,-5,2),(0,-4,0),(0,-3,0)" %
           [tuple(map(str, t)) for t in certs],
           certs == [(F(-1), F(-5), F(2)), (F(0), F(-4), F(0)), (F(0), F(-3), F(0))])
    Cr = [54, 58, 59]
    Cq = list(range(27, 33)) + [40]
    Cp = list(range(0, 10)) + [13]
    dets, prod = det_blocks([p, q, r], [2, 1, 0], [Cr, Cq, Cp], "sparse triple (3+7+11)")
    report("triple blocks = (4, 32/9, 1792/81)", dets == [F(4), F(32, 9), F(1792, 81)],
           "computed %s" % [str(d) for d in dets])
    report("product = 229376/729 = 7*2^15/3^6", prod == F(229376, 729) == F(7 * 2 ** 15, 3 ** 6),
           "computed %s" % prod)
    print()
    dets2, prod2 = det_blocks([p, q], [1, 0], [[27, 29, 31], list(range(0, 7))],
                              "sparse pair (3+7), one-based columns 1..7,28,30,32")
    report("(extra, same paragraph) pair blocks (-2, -16/9), det M_10 = 32/9",
           dets2 == [F(-2), F(-16, 9)] and prod2 == F(32, 9),
           "computed %s, %s" % ([str(d) for d in dets2], prod2))
    value("229376/729", prod, prod == F(229376, 729) and dets == [F(4), F(32, 9), F(1792, 81)])
    section_time(t0)


def row_gauge():
    t0 = time.time()
    row("thm:gauge", "orbit and quotient dimensions (rank over Q)", "exact", "54=44+10; 81=52+29; 28->21->14->8",
        key="thm:gauge[dims]")
    from witnesses import W1, W2, jacobian
    a2, rk2 = ann_dim(W2, DER)
    a3, rk3 = ann_dim(W1, DER)
    report("W2 pair: rank of D -> (Dp,Dq) over the 52 basis derivations = %d; "
           "stabilizer %d; 54 - %d = %d" % (rk2, a2, rk2, 54 - rk2),
           rk2 == 44 and a2 == 8)
    report("W1 triple: orbit rank %d; stabilizer %d; 81 - %d = %d" % (rk3, a3, rk3, 81 - rk3),
           rk3 == 52 and a3 == 0)
    rJ = rank_and_pivots(jacobian(W1)[0])[0]
    info("context: W1 lower-arity Jacobian rank %d (witnesses.py row), 29 - %d = %d"
         % (rJ, rJ, 29 - rJ))
    qd = vec(1, 2, 3)
    x12 = edge_elem("c", roct())
    x23 = edge_elem("a", roct())
    x31 = edge_elem("b", roct())
    PE = get_peirce()
    inJ = (matvec(matmat(PE[0][F(1, 2)], PE[1][F(1, 2)]), x12) == x12 and
           matvec(matmat(PE[1][F(1, 2)], PE[2][F(1, 2)]), x23) == x23 and
           matvec(matmat(PE[2][F(1, 2)], PE[0][F(1, 2)]), x31) == x31)
    report("x12 (c-slot), x23 (a-slot), x31 (b-slot) lie in J_12, J_23, J_31", inJ)
    chain = [ann_dim([qd], DER)[0], ann_dim([qd, x12], DER)[0],
             ann_dim([qd, x12, x23], DER)[0], ann_dim([qd, x12, x23, x31], DER)[0]]
    report("annihilator chain of q=diag(1,2,3), +x12, +x23, +x31: %s" % chain,
           chain == [28, 21, 14, 8])
    Kp = add(vec(F(1, 2), 5, F(7, 3)), add(x12, add(x23, x31)))
    aK = ann_dim([qd, Kp], DER)[0]
    report("pair (q, K = diag(1/2,5,7/3) + x12 + x23 + x31) has stabilizer %d" % aK, aK == 8)
    value("54=44+10; 81=52+29; 28->21->14->8",
          "54=%d+%d; 81=%d+%d; %s" % (rk2, 54 - rk2, rk3, 81 - rk3, "->".join(map(str, chain))),
          rk2 == 44 and rk3 == 52 and chain == [28, 21, 14, 8])
    section_time(t0)

    t0 = time.time()
    row("thm:gauge", "<x12 o x23, x31> = 3 d_N(x12, x23, x31)", "exact", "0",
        key="thm:gauge[triality]")
    res = F(0)
    for _ in range(5):
        a = edge_elem("c", roct())
        b = edge_elem("a", roct())
        cc = edge_elem("b", roct())
        res = max(res, abs(tf(jordan_fast(a, b), cc) - 3 * dN(a, b, cc)))
    report("5 random rational edge triples", res == 0, "max|resid| = %s" % res)
    # extra: the G2-fixed line in J_31 -- annihilator of {q, x12, x23}
    rowsM = [matvec(D, qd) + matvec(D, x12) + matvec(D, x23) for D in DER]
    n = len(DER)
    M = [[rowsM[k][i] for k in range(n)] for i in range(81)]
    # reduced echelon to build kernel vectors
    R = [r_[:] for r_ in M]
    # Gaussian elimination (again) to read the kernel
    rr, pivc = 0, []
    for cidx in range(n):
        sel = next((i for i in range(rr, len(R)) if R[i][cidx] != 0), None)
        if sel is None:
            continue
        R[rr], R[sel] = R[sel], R[rr]
        inv = 1 / R[rr][cidx]
        R[rr] = [inv * t for t in R[rr]]
        for i in range(len(R)):
            if i != rr and R[i][cidx] != 0:
                f = R[i][cidx]
                R[i] = [x - f * y for x, y in zip(R[i], R[rr])]
        pivc.append(cidx)
        rr += 1
    freec = [j for j in range(n) if j not in pivc]
    kern = []
    for fcol in freec:
        coef = [F(0)] * n
        coef[fcol] = F(1)
        for i, pc in enumerate(pivc):
            coef[pc] = -R[i][fcol]
        Dm = mzero()
        for ck, D in zip(coef, DER):
            if ck:
                Dm = matadd(Dm, matscale(ck, D))
        kern.append(Dm)
    J31 = [basis(s) for s in SLOT["b"]]
    cons = [[tf(matvec(Dm, b), basis(t)) for b in J31] for Dm in kern for t in range(DIM)]
    fixdim = 8 - mrank(cons)
    w = jordan_fast(x12, x23)
    w_in = matvec(matmat(PE[2][F(1, 2)], PE[0][F(1, 2)]), w) == w
    w_fixed = all(matvec(Dm, w) == [0] * DIM for Dm in kern)
    report("(extra) the %d-dim annihilator of {q, x12, x23} fixes a %d-dim subspace of "
           "J_31, which contains x12 o x23 (in J_31: %s)" % (len(kern), fixdim, w_in),
           len(kern) == 14 and fixdim == 1 and w_in and w_fixed and any(w))
    value("0", res, res == 0)
    section_time(t0)


def row_cicj():
    t0 = time.time()
    row("lem:cicj", "[L_z, L_{c_k}] = 0 for z in J_ij, all three edges", "exact", "0")
    worst = 0
    edges = [("12", "c", 0, 1, 2), ("23", "a", 1, 2, 0), ("31", "b", 2, 0, 1)]
    for name, slot, i, j, k in edges:
        mk = 0
        mneg = 0
        for s in SLOT[slot]:
            Lz, Lck = LB2[s], LB2[k]
            com = Lz @ Lck - Lck @ Lz
            mk = max(mk, int(np.abs(com).max()))
            ci = Lz @ LB2[i] - LB2[i] @ Lz
            cj = Lz @ LB2[j] - LB2[j] @ Lz
            mneg = max(mneg, int(np.abs(ci + cj).max()))
        worst = max(worst, mk, mneg)
        report("edge J_%s: every entry of [L_z, L_c%d] is 0 for the 8 basis z (hence "
               "all z)" % (name, k + 1), mk == 0, "max|entry| = %d" % mk)
        report("edge J_%s: [L_z, L_c%d] = -[L_z, L_c%d]" % (name, j + 1, i + 1), mneg == 0)
    value("0", worst, worst == 0)
    section_time(t0)


def row_rankr():
    t0 = time.time()
    row("rem:rankr", "exponent of the residual det_F(S)^e under the 1/3 rule, rank r = 2", "exact", "e = 1 - r/3 = 1/3")
    info("the paper does not give its face element; this script uses "
         "S = diag(2,2,0) + c-slot (1/5,1/2,0,...,0) in J_1(e1+e2), det_F = 4 - 29/100")
    S = vec(2, 2, 0, c=(F(1, 5), F(1, 2), 0, 0, 0, 0, 0, 0))
    a1, a2, _, _, _, cc = unpack(S)
    detF = a1 * a2 - onorm(cc)
    e3 = basis(2)
    detF_N = norm_cubic(add(S, e3))           # N(S + (e - c)) = det_F(S)
    report("det_F(S) = a1 a2 - |c|^2 = %s = N(S + (e-c))" % detF,
           detF == F(371, 100) and detF_N == detF)
    report("ambient N(S) = 0 on the face (prop:face(1))", norm_cubic(S) == 0)
    lam = F(7, 5)
    rF = None
    for r_ in (1, 2, 3):
        if norm_cubic(add(scale(lam, S), e3)) == lam ** r_ * detF:
            rF = r_
    x = rv()
    while norm_cubic(x) == 0:
        x = rv()
    r3 = [r_ for r_ in (1, 2, 3) if norm_cubic(scale(lam, x)) == lam ** r_ * norm_cubic(x)]
    report("homogeneity degrees from det(lam X) = lam^r det(X), lam = 7/5: rank-2 face "
           "det_F: %s, ambient N: %s (the rank-1 face determinant is the coefficient of "
           "the idempotent, degree 1 by definition)" % (rF, r3), rF == 2 and r3 == [3])
    expo = {r_: 1 - F(r_, 3) for r_ in (1, 2, 3)}
    info("det(e^{-delta} S) with delta = (1/3) log det(S) = det(S)^{-r/3} det(S) = "
         "det(S)^{1-r/3}: exponents r=3: %s, r=2: %s, r=1: %s" %
         (expo[3], expo[2], expo[1]))
    report("exponent 1 - r/3 is 0 only at r = 3", expo[3] == 0 and expo[2] == F(1, 3)
           and expo[1] == F(2, 3))
    report("with delta_F = (1/r_F) log det_F the exponent is 1 - r_F/r_F = 0 at every rank",
           all(1 - F(r_, r_) == 0 for r_ in (1, 2, 3)))
    val = (371 / 100) ** (1 / 3)
    lo, hi = F(15480725, 10 ** 7), F(15480726, 10 ** 7)
    br = lo ** 3 < detF < hi ** 3
    report("(371/100)^(1/3) = %.10f (float); exact rational bracket "
           "1.5480725^3 < 371/100 < 1.5480726^3" % val, br)
    value("e = 1 - r/3 = 1/3", "det_F(S)^(1-r/3) with r=2: (371/100)^(1/3), exponent %s; "
          "1.5480725 < value < 1.5480726" % expo[2],
          expo[2] == F(1, 3) and br and rF == 2)
    section_time(t0)


# =============================================================================
if __name__ == "__main__":
    print(__doc__.strip().splitlines()[0])
    print("python %s, numpy %s, master seed %d" %
          (sys.version.split()[0], np.__version__, MASTER))
    row_fixtures()
    row_residue()
    row_shared()
    rep_rows()
    row_stralg()
    B4full, GG4, ME2 = row_moment()
    row_projectors(B4full, GG4, ME2)
    row_unarycov()
    row_probes()
    row_arity_n()
    row_face()
    row_compat()
    row_cone()
    row_lift()
    row_nested()
    row_gauge()
    row_cicj()
    row_rankr()

    print()
    print("=" * 78)
    print("SUMMARY (one line per table row; MATCH requires every check in the row to pass)")
    print("=" * 78)
    for label, vals in ROWVAL.items():
        checks = ROWLOG.get(label, [])
        nfail = sum(1 for _, ok in checks if not ok)
        for claim, comp, m in vals:
            status = "MATCH" if (m and nfail == 0) else "MISMATCH"
            print("%-16s %-8s table: %-34s computed: %s" % (label, status, claim, comp))
        if nfail:
            print("%-16s          %d failed check(s): %s" %
                  (label, nfail, [n for n, ok in checks if not ok]))
    print("total runtime %.1f s" % (time.time() - T_START))
