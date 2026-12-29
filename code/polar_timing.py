"""polar_timing.py --- three ways to compute the compact factor U of a pair (q, K) of positive elements of H_3(O).

Written before the run:
Tasks.   (1) U v for one vector v.   (2) the spectrum of U, that is, the eigenvalues w_1, w_2, w_3 of W up to conjugation.
Routes.  A  form the 27 x 27 matrix P(q^1/2) P(K^1/2) and take its polar factor from a singular value decomposition.
         B  find the pair in H_3(C) from invariants, then one polar decomposition of 3 x 3 matrices (task 2 only).
         C  U = P(S^-1/2) P(q^1/2) P(K^1/2) with S = P(q^1/2) K, by Jordan products only, no matrix decomposition (task 1).
Data.    10000 pairs with random frames and eigenvalues drawn log-uniformly from [1, 100]; batches of 1, 64 and 4096.
Measure. Processor time per pair on one thread (median of 5 passes), and the largest and median error against 40 digits (200 pairs).
Answer.  A route is cheaper if it takes less time at every batch size and its median error is not more than ten times larger.
Square roots in A and C use the same closed formula (Hoger and Carlson), so the routes differ only in what is compared.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys, time, json, numpy as np, mpmath as mp
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
from albert_num import T, G, E
T2 = T.transpose(0, 2, 1).reshape(27, 729); R = np.sqrt(G)
def L(x): return (x @ T2).reshape(-1, 27, 27)                       # L(x) y = x o y, a batch of matrices
def ap(M, y): return (M @ y[..., None])[..., 0]
def tr(x): return x[:, :3].sum(1)
def eig(x, x2):                                                     # eigenvalues, from the generic cubic
    t = tr(x) / 3; y = x - t[:, None] * E; y2 = x2 - 2 * t[:, None] * x + (t ** 2)[:, None] * E
    p = np.maximum(tr(y2) / 6, 1e-300); d = (y2 * y * G).sum(1) / 6; r = np.sqrt(p)
    f = np.arccos(np.clip(d / r ** 3, -1, 1)) / 3
    return t[:, None] + 2 * r[:, None] * np.cos(f[:, None] - 2 * np.pi / 3 * np.arange(3))
def root(x, x2):                                                    # x^(1/2) and its inverse
    m = np.sqrt(eig(x, x2)); a = m.sum(1); b = m[:, 0] * m[:, 1] + m[:, 0] * m[:, 2] + m[:, 1] * m[:, 2]; c = m.prod(1)
    s = ((a * c)[:, None] * E + (a * a - b)[:, None] * x - x2) / (a * b - c)[:, None]
    return s, (x - a[:, None] * s + b[:, None] * E) / c[:, None]
def quad(Lb, Lb2, y): return 2 * ap(Lb, ap(Lb, y)) - ap(Lb2, y)     # P(b) y
def routeA(q, K, v):
    Lq, LK = L(q), L(K); a, _ = root(q, ap(Lq, q)); c, _ = root(K, ap(LK, K)); La, Lc = L(a), L(c)
    M = (2 * La @ La - Lq) @ (2 * Lc @ Lc - LK); M = R[:, None] * M / R
    u, _, w = np.linalg.svd(M); U = u @ w
    return ap(U, v * R) / R, U
def spectrumA(U): return np.linalg.eigvals(U)
def routeC(q, K, v):
    Lq, LK = L(q), L(K); a, _ = root(q, ap(Lq, q)); c, _ = root(K, ap(LK, K)); La, Lc = L(a), L(c)
    S = quad(La, Lq, K); LS = L(S); S2 = ap(LS, S); _, d = root(S, S2)
    Ld = L(d); return quad(Ld, L(ap(Ld, d)), quad(La, Lq, quad(Lc, LK, v)))
def routeB(q, K):
    n = len(q); q2, K2 = ap(L(q), q), ap(L(K), K); l = eig(q, q2)
    e = np.stack([(q2 - (l[:, b] + l[:, c])[:, None] * q + (l[:, b] * l[:, c])[:, None] * E) / ((l[:, a] - l[:, b]) * (l[:, a] - l[:, c]))[:, None]
                  for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1))], 1)          # spectral frame of q
    k = ((e * G) * K[:, None]).sum(2); r = ((e * G) * K2[:, None]).sum(2) - k * k  # r_a = |x_ab|^2 + |x_ac|^2
    h = r.sum(1)[:, None] / 2 - r; h = np.maximum(h, 0)                            # h_a = |x_bc|^2
    t, t2, t3 = tr(K), tr(K2), (K2 * K * G).sum(1); N = (t ** 3 - 3 * t * t2 + 2 * t3) / 6
    re = (N - k.prod(1) + (k * h).sum(1)) / 2; ab = np.sqrt(h.prod(1)); im = np.sqrt(np.maximum(ab ** 2 - re ** 2, 0))
    X = np.zeros((n, 3, 3), complex); x = np.sqrt(h)
    X[:, 0, 0], X[:, 1, 1], X[:, 2, 2] = k.T; X[:, 0, 1] = X[:, 1, 0] = x[:, 2]; X[:, 1, 2] = X[:, 2, 1] = x[:, 0]
    ph = (re + 1j * im) / np.maximum(ab, 1e-300); X[:, 2, 0] = x[:, 1] * ph; X[:, 0, 2] = X[:, 2, 0].conj()
    w, V = np.linalg.eigh(X); M = np.sqrt(l)[:, :, None] * ((V * np.sqrt(np.maximum(w, 0))[:, None]) @ V.conj().transpose(0, 2, 1))
    u, _, z = np.linalg.svd(M); return np.linalg.eigvals(u @ z)
def pairs(n, r):
    def one():
        x = r.normal(size=(n, 27)); x2 = ap(L(x), x); l = eig(x, x2); g = np.exp(r.uniform(0, np.log(100), (n, 3))); y = 0
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            y = y + (g[:, a] / ((l[:, a] - l[:, b]) * (l[:, a] - l[:, c])))[:, None] * (x2 - (l[:, b] + l[:, c])[:, None] * x + (l[:, b] * l[:, c])[:, None] * E)
        return y
    return one(), one()
# --- reference with 40 digits, by route C and Newton's iteration for the square roots, and W from the same numbers
mp.mp.dps = 40; NZ = [(i, j, k, mp.mpf(T[i, j, k])) for i, j, k in np.argwhere(T)]
def jp(x, y):
    z = [mp.mpf(0)] * 27
    for i, j, k, c in NZ: z[k] += c * x[i] * y[j]
    return z
def mroot(x):
    x2 = jp(x, x); t = x[0] + x[1] + x[2]; t2 = x2[0] + x2[1] + x2[2]; t3 = sum(mp.mpf(G[i]) * x[i] * x2[i] for i in range(27))
    m = [mp.sqrt(mp.re(z)) for z in mp.polyroots([1, -t, (t * t - t2) / 2, -(t ** 3 - 3 * t * t2 + 2 * t3) / 6], maxsteps=200, extraprec=200)]
    a, b, c = sum(m), m[0] * m[1] + m[0] * m[2] + m[1] * m[2], m[0] * m[1] * m[2]; e = [mp.mpf(z) for z in E]
    s = [(a * c * e[i] + (a * a - b) * x[i] - x2[i]) / (a * b - c) for i in range(27)]
    return s, [(x[i] - a * s[i] + b * e[i]) / c for i in range(27)]
def mquad(b, b2, y): u = jp(b, jp(b, y)); w = jp(b2, y); return [2 * u[i] - w[i] for i in range(27)]
def reference(q, K, v):
    q, K, v = [[mp.mpf(float(z)) for z in y] for y in (q, K, v)]; a, _ = mroot(q); c, _ = mroot(K); S = mquad(a, q, K); _, d = mroot(S); d2 = jp(d, d)
    U = lambda y: mquad(d, d2, mquad(a, q, mquad(c, K, y)))
    dac = jp(jp(d, a), c); re = dac[0] + dac[1] + dac[2]            # Re tr W
    tU = sum(U([mp.mpf(int(i == j)) for i in range(27)])[j] for j in range(27))  # tr U = |tr W|^2 + 6 Re tr W
    im = mp.sqrt(max(tU - 6 * re - re ** 2, 0)); tau = mp.mpc(re, im)
    return np.array([float(z) for z in U(v)]), np.array([complex(z) for z in mp.polyroots([1, -tau, mp.conj(tau), -1], maxsteps=300, extraprec=300)])
def dist(w, z):                                                     # distance of two spectra, up to conjugation
    from itertools import permutations
    return min(max(abs(w[list(p)] - y)) for y in (z, z.conj()) for p in permutations(range(3)))
if __name__ == "__main__":
    r = np.random.default_rng(20261225); q, K = pairs(10000, r); v = r.normal(size=q.shape); out = {"time_us": {}, "error": {}}
    for B, n in ((1, 200), (64, 10000 // 64 * 64), (4096, 8192)):
        def clock(f):
            t = []
            for _ in range(5):
                s = time.process_time()
                for i in range(0, n, B): f(q[i:i + B], K[i:i + B], v[i:i + B])
                t.append((time.process_time() - s) / n * 1e6)
            return round(float(np.median(t)), 1)
        out["time_us"][B] = {"A, U v": clock(lambda q, K, v: routeA(q, K, v)), "C, U v": clock(routeC),
                             "A, spectrum": clock(lambda q, K, v: spectrumA(routeA(q, K, v)[1])), "B, spectrum": clock(lambda q, K, v: routeB(q, K))}
        print(B, out["time_us"][B], flush=True)
    m = 200; a, U = routeA(q[:m], K[:m], v[:m]); c = routeC(q[:m], K[:m], v[:m]); b = routeB(q[:m], K[:m]); sa = spectrumA(U); ea, ec, eb, es = [], [], [], []
    for i in range(m):
        x, w = reference(q[i], K[i], v[i]); nv = np.linalg.norm(x * R)
        ea.append(np.linalg.norm((a[i] - x) * R) / nv); ec.append(np.linalg.norm((c[i] - x) * R) / nv); eb.append(dist(b[i], w))
        full = np.concatenate([np.ones(3)] + [np.repeat(w, 3), np.repeat(w.conj(), 3)] + [[w[i_] / w[j_] for i_ in range(3) for j_ in range(3) if i_ != j_]])
        z = list(sa[i]); e = 0                                       # greedy matching of the 27 eigenvalues
        for y in full: k = int(np.argmin(np.abs(np.array(z) - y))); e = max(e, abs(z.pop(k) - y))
        es.append(e)
    for k, e in (("A, U v", ea), ("C, U v", ec), ("A, spectrum", es), ("B, spectrum", eb)): out["error"][k] = dict(median=float(np.median(e)), largest=float(np.max(e)))
    print(json.dumps(out["error"], indent=1)); json.dump(dict(out, errors=dict(A=ea, C=ec, As=es, B=eb)), open("polar_timing.json", "w"), indent=1)
