"""Exact check of the reconstruction, eiconal and contraction identities."""
from fractions import Fraction as F
import random
from albert_exact import *
from returns import VB, VD, inverse

struct_tensor()
rnd = random.Random(20260810)


def rv(m=2):
    return vec(rnd.randint(-m, m), rnd.randint(-m, m), rnd.randint(-m, m),
               tuple(F(rnd.randint(-m, m)) for _ in range(8)),
               tuple(F(rnd.randint(-m, m)) for _ in range(8)),
               tuple(F(rnd.randint(-m, m)) for _ in range(8)))


def rvV(m=2):
    return PiV(rv(m))


def star(x, y):
    return PiV(jordan_fast(x, y))


def q(x, y):
    return tf(x, y)


def rep(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    return ok


def sumV(f):
    """sum over a trace-form orthonormal basis of V, via the dual basis."""
    tot = None
    for a, b in zip(VB, VD):
        t = f(a, b)
        tot = t if tot is None else (add(tot, t) if isinstance(t, list) else tot + t)
    return tot


if __name__ == "__main__":
    x, y, z = rvV(), rvV(), rvV()
    a, b = F(rnd.randint(-3, 3)), F(rnd.randint(-3, 3))

    # reconstruction of the full product from the traceless one
    lhs = jordan_fast(add(scale(a, E), x), add(scale(b, E), y))
    rhs = add(add(scale(a * b + q(x, y) / 3, E),
                  add(scale(a, y), scale(b, x))), star(x, y))
    rep("(ae+x)o(be+y) = (ab + q(x,y)/3)e + ay + bx + x*y", lhs == rhs)

    # radial split of the norm
    rep("N(ae+x) = a^3 - (a/2) q(x,x) + N(x)",
        norm_cubic(add(scale(a, E), x))
        == a ** 3 - a * q(x, x) / 2 + norm_cubic(x))

    # adjoint and inverse
    X = rv()
    rep("X^# = XoX - tr(X)X + (tr(X)^2 - q(X,X))e/2",
        adjoint(X) == add(sub(jordan_fast(X, X), scale(tr(X), X)),
                          scale((tr(X) ** 2 - tf(X, X)) / 2, E)))

    # companion normalization d = 3 d_N on V
    rep("d(x,y,z) := q(x*y,z) = 3 d_N(x,y,z) on V",
        q(star(x, y), z) == 3 * dN(x, y, z))
    rep("d(x,x,x) = 3 N(x)", q(star(x, x), x) == 3 * norm_cubic(x))

    # cubic polarization in both normalizations
    rep("N(x+y)-N(x)-N(y) = 3 d_N(x,x,y) + 3 d_N(x,y,y) = d(x,x,y)+d(x,y,y)",
        norm_cubic(add(x, y)) - norm_cubic(x) - norm_cubic(y)
        == 3 * dN(x, x, y) + 3 * dN(x, y, y)
        == q(star(x, x), y) + q(star(x, y), y))

    # eiconal reductions
    rep("q(x*x, x*x) = q(x,x)^2 / 6",
        q(star(x, x), star(x, x)) == q(x, x) ** 2 / 6)
    rep("(x*x)*x = q(x,x) x / 6", star(star(x, x), x) == scale(q(x, x) / 6, x))
    lhs = add(add(star(star(x, y), z), star(star(y, z), x)), star(star(z, x), y))
    rhs = scale(F(1, 6), add(add(scale(q(x, y), z), scale(q(y, z), x)),
                             scale(q(z, x), y)))
    rep("(x*y)*z + (y*z)*x + (z*x)*y = (q(x,y)z + q(y,z)x + q(z,x)y)/6",
        lhs == rhs)

    # exact contractions over an orthonormal basis of V
    s0 = sumV(lambda u, ud: star(u, ud))
    rep("sum_i e_i * e_i = 0", s0 == [F(0)] * DIM)
    s1 = sumV(lambda u, ud: star(u, star(x, ud)))
    rep("sum_i e_i * (x * e_i) = (7/3) x", s1 == scale(F(7, 3), x))
    s2 = sumV(lambda u, ud: star(star(x, u), star(y, ud)))
    rep("sum_i (x*e_i)*(y*e_i) = -(x*y)", s2 == scale(-1, star(x, y)))
    s3 = sumV(lambda u, ud: star(u, star(x, star(y, ud))))
    rep("sum_i e_i*(x*(y*e_i)) = -(x*y)", s3 == scale(-1, star(x, y)))

    # Peirce triple products at a primitive idempotent
    p = basis(0)                                   # e_1
    def triple(u, v, w):
        return sub(add(jordan_fast(u, jordan_fast(v, w)),
                       jordan_fast(w, jordan_fast(u, v))),
                   jordan_fast(v, jordan_fast(u, w)))
    def P1(w):
        return jordan_fast(p, jordan_fast(p, w))   # not a projector in general
    # spectral projectors of L_p on J:  eigenvalues 1, 1/2, 0
    Lp = L(p)
    I27 = eye()
    Phalf = matmat(matscale(4, matsub(Lp, matscale(F(1, 1), matscale(1, I27)))),
                   Lp)                              # placeholder, replaced below
    def proj(lam):
        M = eye()
        for mu in (F(1), F(1, 2), F(0)):
            if mu == lam:
                continue
            M = matmat(M, matscale(F(1) / (lam - mu), matsub(Lp, matscale(mu, I27))))
        return M
    Pi1, Pihalf, Pi0 = proj(F(1)), proj(F(1, 2)), proj(F(0))
    u = matvec(Pihalf, rv())
    v = matvec(Pihalf, rv())
    rep("{u,v,p} = P_1(u o v) for u,v in J_{1/2}(p)",
        triple(u, v, p) == matvec(Pi1, jordan_fast(u, v)))
    rep("{u,p,v} = P_0(u o v) for u,v in J_{1/2}(p)",
        triple(u, p, v) == matvec(Pi0, jordan_fast(u, v)))
