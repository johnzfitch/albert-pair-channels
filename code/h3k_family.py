"""h3k_family.py --- the rank-and-degree constants of lem:multrace and rem:family.

Builds H_r(K) over Q for K = R, C, H, O (Cayley-Dickson doubling, dim K = d = 1, 2,
4, 8) as Hermitian r x r matrices with the Jordan product (XY + YX)/2, in exact
rational arithmetic, and computes:
  1. lem:multrace: the constants a, b in tr(L_x L_y) = a <x,y> + b tr x tr y, solved
     from random rational x, y and checked on further draws, for every simple
     Euclidean Jordan algebra in range: H_r(K) for r = 2..5 when d <= 4, and r = 2, 3
     when d = 8 (H_r(O) is a Jordan algebra only for r <= 3);
  2. rem:family at r = 3: beta beta* on Der(J), with beta(u (x) v) = [L_u, L_v] and
     beta* the adjoint for the inner product Lambda^2 V inherits from V (x) V and
     <D,E> = -tr(DE) on Der,
     computed from the definition through dual bases (no use of a);
  3. rem:family at r = 3: C C* on V, with C(x (x) y) = Pi_V(x X y) and the cross
     product x X y = (x+y)# - x# - y#, x# = x^2 - (tr x) x + sigma_2(x) e.
Every printed constant is computed; a line reads PASS only when the computed value
equals the closed form of lem:multrace, (a_{3,d})^2, or (dim J + 1)/3.
Run from this directory:  python h3k_family.py
"""
import random
from fractions import Fraction as F

rnd = random.Random(20260809)


# ------------------------------------------------------- Cayley-Dickson algebra
def cd_mul(u, v):
    n = len(u)
    if n == 1:
        return (u[0] * v[0],)
    h = n // 2
    a, b, c, d = u[:h], u[h:], v[:h], v[h:]
    ac, dcb = cd_mul(a, c), cd_mul(cd_conj(d), b)
    da, bcc = cd_mul(d, a), cd_mul(b, cd_conj(c))
    return tuple(x - y for x, y in zip(ac, dcb)) + tuple(x + y for x, y in zip(da, bcc))


def cd_conj(u):
    if len(u) == 1:
        return u
    h = len(u) // 2
    return cd_conj(u[:h]) + tuple(-x for x in u[h:])


# ------------------------------------------------------------- H_r(K) as vectors
class Herm:
    def __init__(self, r, d):
        self.r, self.d = r, d
        self.pairs = [(i, j) for i in range(r) for j in range(i + 1, r)]
        self.dim = r + d * len(self.pairs)
        self.T = self._structure()

    def to_mat(self, x):
        r, d = self.r, self.d
        z = tuple(F(0) for _ in range(d))
        M = [[z for _ in range(r)] for _ in range(r)]
        for i in range(r):
            M[i][i] = (x[i],) + z[1:]
        for k, (i, j) in enumerate(self.pairs):
            a = tuple(x[r + k * d: r + (k + 1) * d])
            M[i][j], M[j][i] = a, cd_conj(a)
        return M

    def to_vec(self, M):
        r, d = self.r, self.d
        v = [M[i][i][0] for i in range(r)]
        for (i, j) in self.pairs:
            v += list(M[i][j])
        return v

    def _mm(self, X, Y):
        r, d = self.r, self.d
        out = []
        for i in range(r):
            row = []
            for j in range(r):
                acc = [F(0)] * d
                for k in range(r):
                    p = cd_mul(X[i][k], Y[k][j])
                    acc = [s + t for s, t in zip(acc, p)]
                row.append(tuple(acc))
            out.append(row)
        return out

    def _jordan_raw(self, x, y):
        X, Y = self.to_mat(x), self.to_mat(y)
        A, B = self._mm(X, Y), self._mm(Y, X)
        S = [[tuple((s + t) / 2 for s, t in zip(A[i][j], B[i][j])) for j in range(self.r)]
             for i in range(self.r)]
        return self.to_vec(S)

    def _structure(self):
        basis = [[F(int(i == k)) for i in range(self.dim)] for k in range(self.dim)]
        return [[self._jordan_raw(basis[i], basis[j]) for j in range(self.dim)]
                for i in range(self.dim)]

    def jo(self, x, y):
        out = [F(0)] * self.dim
        for i, xi in enumerate(x):
            if xi:
                for j, yj in enumerate(y):
                    if yj:
                        c = xi * yj
                        for k, t in enumerate(self.T[i][j]):
                            if t:
                                out[k] += c * t
        return out

    def L(self, x):
        cols = [self.jo(x, [F(int(i == k)) for i in range(self.dim)]) for k in range(self.dim)]
        return [[cols[k][i] for k in range(self.dim)] for i in range(self.dim)]

    def tr(self, x):
        return sum(x[:self.r], F(0))

    def tf(self, x, y):
        return self.tr(self.jo(x, y))

    @property
    def e(self):
        return [F(1)] * self.r + [F(0)] * (self.dim - self.r)

    def rand(self, m=2):
        return [F(rnd.randint(-m, m)) for _ in range(self.dim)]

    def PiV(self, x):
        t = self.tr(x) / self.r
        return [xi - t * ei for xi, ei in zip(x, self.e)]


# ------------------------------------------------------------- matrix helpers
def mm(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum((A[i][k] * B[k][j] for k in range(m) if A[i][k] and B[k][j]), F(0))
             for j in range(p)] for i in range(n)]


def mtr(A):
    return sum((A[i][i] for i in range(len(A))), F(0))


def msub(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mscale(c, A):
    return [[c * a for a in r] for r in A]


def madd(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def inverse(M):
    n = len(M)
    A = [row[:] + [F(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        s = next(i for i in range(c, n) if A[i][c] != 0)
        A[c], A[s] = A[s], A[c]
        inv = 1 / A[c][c]
        A[c] = [inv * t for t in A[c]]
        for i in range(n):
            if i != c and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[c])]
    return [row[n:] for row in A]


def bracket(A, B):
    return msub(mm(A, B), mm(B, A))


# ---------------------------------------------------------------- 1. lem:multrace
def multrace(H):
    x1, y1, x2, y2 = H.rand(), H.rand(), H.rand(), H.rand()
    t1, t2 = mtr(mm(H.L(x1), H.L(y1))), mtr(mm(H.L(x2), H.L(y2)))
    M = [[H.tf(x1, y1), H.tr(x1) * H.tr(y1)], [H.tf(x2, y2), H.tr(x2) * H.tr(y2)]]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    assert det != 0
    a = (t1 * M[1][1] - M[0][1] * t2) / det
    b = (M[0][0] * t2 - t1 * M[1][0]) / det
    ok = True
    for _ in range(3):
        x, y = H.rand(), H.rand()
        ok &= mtr(mm(H.L(x), H.L(y))) == a * H.tf(x, y) + b * H.tr(x) * H.tr(y)
    return a, b, ok


# ------------------------------------------------- 2. and 3. at r = 3
def v_basis(H):
    """A rational basis of V = ker tr and its trace-form dual basis."""
    r, dim = H.r, H.dim
    unit = lambda k: [F(int(i == k)) for i in range(dim)]
    B = [[a - b for a, b in zip(unit(i), unit(i + 1))] for i in range(r - 1)]
    B += [unit(k) for k in range(r, dim)]
    G = [[H.tf(a, b) for b in B] for a in B]
    Gi = inverse(G)
    D = [[sum((Gi[i][j] * B[j][k] for j in range(len(B))), F(0)) for k in range(dim)]
         for i in range(len(B))]
    return B, D


def sharp(H, x):
    x2 = H.jo(x, x)
    s2 = (H.tr(x) ** 2 - H.tr(x2)) / 2
    return [a - H.tr(x) * b + s2 * c for a, b, c in zip(x2, x, H.e)]


def cross(H, x, y):
    s = sharp(H, [a + b for a, b in zip(x, y)])
    return [p - q - t for p, q, t in zip(s, sharp(H, x), sharp(H, y))]


def beta_beta_star(H, B, Dl):
    """beta beta* D, with Lambda^2 V inside V (x) V carrying the induced trace-form inner
    product (the convention of thm:moment, where mu* D = sum_a b_a (x) D b_a) and
    beta(u (x) v) = [L_u, L_v]:  beta beta* D = sum_{i,j} <beta(b_i (x) b_j), D>
    beta(b^i (x) b^j) over all ordered pairs, with <D,E> = -tr(DE) on Der(J)."""
    LB = [H.L(b) for b in B]
    LD = [H.L(b) for b in Dl]
    u, v = H.PiV(H.rand()), H.PiV(H.rand())
    D = bracket(H.L(u), H.L(v))
    n = len(B)
    acc = [[F(0)] * H.dim for _ in range(H.dim)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            c = -mtr(mm(bracket(LB[i], LB[j]), D))
            if c:
                acc = madd(acc, mscale(c, bracket(LD[i], LD[j])))
    # acc = lambda D: read lambda off a nonzero entry and confirm proportionality
    k = next((p, q) for p in range(H.dim) for q in range(H.dim) if D[p][q] != 0)
    lam = acc[k[0]][k[1]] / D[k[0]][k[1]]
    return lam, acc == mscale(lam, D)


def cc_star(H, B, Dl):
    w = H.PiV(H.rand())
    acc = [F(0)] * H.dim
    for i in range(len(B)):
        for j in range(len(B)):
            coef = H.tf(cross(H, Dl[i], Dl[j]), w)
            if coef:
                acc = [a + coef * c for a, c in zip(acc, H.PiV(cross(H, B[i], B[j])))]
    k = next(i for i in range(H.dim) if w[i] != 0)
    lam = acc[k] / w[k]
    return lam, acc == [lam * t for t in w]


def main():
    names = {1: "R", 2: "C", 4: "H", 8: "O"}
    print("lem:multrace  tr(L_x L_y) = a <x,y> + b tr x tr y, solved and checked on 3 further draws")
    allok = True
    for d in (1, 2, 4, 8):
        for r in ((2, 3, 4, 5) if d <= 4 else (2, 3)):
            H = Herm(r, d)
            a, b, ok = multrace(H)
            pred = (1 + F(d * (r - 2), 4), F(d, 4))
            good = ok and (a, b) == pred
            allok &= good
            print("   H_%d(%s), dim %2d: a = %s, b = %s   closed form a = %s, b = %s   %s"
                  % (r, names[d], H.dim, a, b, pred[0], pred[1], "PASS" if good else "FAIL"))
    print(("PASS " if allok else "FAIL ") + "lem:multrace on every H_r(K) in range")
    print("rem:family  r = 3:")
    for d in (1, 2, 4, 8):
        H = Herm(3, d)
        B, Dl = v_basis(H)
        dual_ok = all(H.tf(B[i], Dl[j]) == int(i == j) for i in range(len(B)) for j in range(len(B)))
        a = 1 + F(d, 4)
        lam_b, prop_b = beta_beta_star(H, B, Dl)
        lam_c, prop_c = cc_star(H, B, Dl)
        good = dual_ok and prop_b and prop_c and lam_b == a * a and lam_c == F(H.dim + 1, 3)
        print("   H_3(%s), dim %2d: beta beta* = %s I (a^2 = %s), C C* = %s I_V ((dim J + 1)/3 = %s)   %s"
              % (names[d], H.dim, lam_b, a * a, lam_c, F(H.dim + 1, 3), "PASS" if good else "FAIL"))


if __name__ == "__main__":
    main()
