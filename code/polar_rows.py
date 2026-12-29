"""polar_rows.py --- the polar-transport rows of the verification table (sec:table).

Run from this directory:  python polar_rows.py   (saved run: polar_rows_output.txt)
Uses albert_num.py and albert_exact.py (packed coordinates (a1,a2,a3,a,b,c),
trace-form Gram diag(1,1,1,2 I_24)).

Rows covered, in print order:
  thm:ladderf, prop:spin8                    (Der(J) stabilizers and commutants)
  thm:polar, cor:dilationsplit, prop:symmetries, prop:vis, prop:shared-frame,
  prop:relspec                               (pair-map identities)
  thm:parity, thm:curvature (two rows), thm:mixedcartan   (jets)
  prop:su3 (two rows), cor:stratum           (Lie-algebra ranks at generic pairs)
  prop:weights (two rows), cor:fixthree, prop:spectralcert (two rows),
  thm:chartest (trigonometric factorizations), rem:logdomain   (generic pairs)
  cor:tracerec (tr U^m = p_m q_m + 3(p_m+q_m), m <= 3; symbolic and numeric)
  bcor:ceiling, prop:classrank               (class-feature Jacobian)
  hyp:chart                                  (3+3+2+2 Jacobian)
  sec:boundary                               (delta against the closed form)

Sampling follows the Sampling paragraph of sec:verification:
  random positive element  = A.rand_pos(rng, eta=3, sigma)
  random F_4 element       = expm(t xi/|xi|), xi a standard normal combination
                             of the 52 Der(J) basis matrices below, t ~ U[0.2,3.0],
                             |xi| the trace-form operator (Frobenius) norm.
  FIG. 6 family            = the sampler of fig_plates.fig_alcove: per pair
                             sigma ~ U[0.4,6.5], then q, K = rand_pos(rng,3,sigma).
Every random block starts its own generator default_rng(20260809) (the master
seed), so blocks using the same sampler see the same draws.  The generic-pair rows
are run on three lists of 400 pairs (sigma = 1, sigma = 2, the FIG. 6 family),
because several of the measured quantities depend on the spread; the table quotes
sigma = 1 unless a row says otherwise.  Every rank is printed with its relative
threshold and the gap sigma_r/sigma_{r+1} at the cut, and every generic-pair draw
is checked for general position (F_4 stabilizer of the pair of dimension 8).
"""
import itertools
import os
import sys
import time

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import albert_num as A  # noqa: E402

T0 = time.time()
MASTER = 20260809
DIM = 27
Gd = np.diag(A.G)
Gdi = np.diag(1.0 / A.G)
Gh = np.diag(np.sqrt(A.G))
Gi = np.diag(1.0 / np.sqrt(A.G))
I27 = np.eye(DIM)


def tfn(x):
    return np.sqrt(A.tf(x, x))


def adj(M):
    """Trace-form adjoint G^{-1} M^T G."""
    return Gdi @ M.T @ Gd


def rank_gap(M, tol):
    """Numerical rank at relative threshold tol, singular values, gap at the cut."""
    s = np.linalg.svd(M, compute_uv=False)
    r = int(np.sum(s > tol * s[0]))
    if r < len(s):
        gap = s[r - 1] / s[r] if s[r] > 0 else np.inf
    else:
        gap = np.inf
    return r, s, gap


def lg(g):
    return "inf (no singular value below the cut)" if not np.isfinite(g) else "10^%.1f" % np.log10(g)


def section(name):
    print("\n== %s ==   [t = %.1f s]" % (name, time.time() - T0), flush=True)


# ------------------------------------------------------------ Der(J) basis
Ls = [A.L(I27[i]) for i in range(DIM)]
_br = np.array([(Ls[i] @ Ls[j] - Ls[j] @ Ls[i]).ravel()
                for i, j in itertools.combinations(range(DIM), 2)])
_, _sd, _vd = np.linalg.svd(_br, full_matrices=False)
NDER = int(np.sum(_sd > 1e-8 * _sd[0]))
DER = [_vd[k].reshape(DIM, DIM) for k in range(NDER)]   # orthonormal in flat Frobenius
DERM = np.array([D.ravel() for D in DER])               # NDER x 729
GAP_DER = _sd[NDER - 1] / _sd[NDER]


def der_defect(X):
    """Relative distance of X from span Der(J), flat Frobenius on packed matrices."""
    c = DERM @ X.ravel()
    return np.linalg.norm(X.ravel() - DERM.T @ c) / np.linalg.norm(X)


def stab_basis(points, tol=1e-8):
    """Basis of {D in Der : D p = 0 for p in points}; returns (basis, dim, gap)."""
    M = np.array([np.concatenate([D @ p for p in points]) for D in DER]).T
    _, s, vt = np.linalg.svd(M)
    r = int(np.sum(s > tol * s[0]))
    gap = s[r - 1] / s[r] if r < len(s) and s[r] > 0 else np.inf
    return [sum(c * D for c, D in zip(row, DER)) for row in vt[r:]], NDER - r, gap


def rand_F4(rng):
    c = rng.standard_normal(NDER)
    xi = sum(ci * D for ci, D in zip(c, DER))
    t = rng.uniform(0.2, 3.0)
    return expm(t * xi / A.frob(xi))


def family_pair(rng):
    sig = rng.uniform(0.4, 6.5)
    return A.rand_pos(rng, 3.0, sig), A.rand_pos(rng, 3.0, sig), sig


def U_of(q, K):
    return A.polar(q, K)[1]


def inv_J(x):
    return A.func(x, lambda t: 1.0 / t)


def commutant_dim(gens, n, tol=1e-8):
    """dim {X in M_n : [D,X]=0 for D in gens}, via incremental QR of the stacked
    Kronecker system (row-major vec: vec(DX - XD) = (D (x) I - I (x) D^T) vec X)."""
    R = None
    In = np.eye(n)
    for D in gens:
        blk = np.kron(D, In) - np.kron(In, D.T)
        R = blk if R is None else np.vstack([R, blk])
        R = np.linalg.qr(R, mode="r")
    r, s, gap = rank_gap(R, tol)
    return n * n - r, gap


print("polar_rows.py   master seed %d   numpy %s" % (MASTER, np.__version__))
print("Der(J): rank of span{[L_i,L_j]} = %d at relative threshold 1e-8, gap %s"
      % (NDER, lg(GAP_DER)))

# =========================================================== thm:ladderf
section("thm:ladderf  (36, 16, 28)")
e1, e2, e3 = I27[0], I27[1], I27[2]
_, d36, g36 = stab_basis([e3])
r16, _, g16 = rank_gap(np.array([D @ e3 for D in DER]).T, 1e-8)
so8, d28, g28 = stab_basis([e1, e2, e3])
print("dim {D in Der : D e3 = 0}            = %d   (threshold 1e-8, gap %s)" % (d36, lg(g36)))
print("rank of D -> D e3 (orbit dim of e3)   = %d   (threshold 1e-8, gap %s)" % (r16, lg(g16)))
print("dim {D : D e_a = 0, a = 1,2,3}        = %d   (threshold 1e-8, gap %s)" % (d28, lg(g28)))
print("smallest of the three gaps: %s" % lg(min(g36, g16, g28)))
print("so(8) acts trivially on span(e1,e2,e3): max |D e_a| = %.1e"
      % max(np.linalg.norm(D @ e) for D in so8 for e in (e1, e2, e3)))

# =========================================================== prop:spin8
section("prop:spin8  (2, 12, 7)")
c2, gc2 = commutant_dim(DER, DIM)
c12, gc12 = commutant_dim(so8, DIM)
# restriction of so(8) to V = traceless part (Der(J) preserves V)
Pv = I27 - np.outer(A.E, A.E @ Gd) / 3.0
Vb = np.linalg.qr(Pv @ np.random.default_rng(MASTER).standard_normal((DIM, 26)))[0]
Vp = np.linalg.pinv(Vb)
so8V = [Vp @ D @ Vb for D in so8]
leak = max(np.linalg.norm(D @ Vb - Vb @ (Vp @ D @ Vb)) for D in so8)
c7, gc7 = commutant_dim(so8V, 26)
print("dim End_{F4}(J)     = dim commutant of Der(J) on J   = %d  (threshold 1e-8, gap %s)" % (c2, lg(gc2)))
print("dim End_{Spin8}(J)  = dim commutant of so(8) on J    = %d  (threshold 1e-8, gap %s)" % (c12, lg(gc12)))
print("dim End_{Spin8}(V)  = dim commutant of so(8) on V    = %d  (threshold 1e-8, gap %s)" % (c7, lg(gc7)))
print("(so(8) preserves V: residual %.1e)   smallest gap %s" % (leak, lg(min(gc2, gc12, gc7))))

# =========================================================== pair-map identities
SPREADS = (0.5, 1.0, 2.0, 4.0)
NPER = 25
section("thm:polar  (U in Aut(J); AA* = P(S); det_J S~ = 1)   %d draws at each sigma in %s"
        % (NPER, SPREADS))
rng = np.random.default_rng(MASTER)
res = {k: [] for k in ("aut", "ue", "orth", "aas", "fac", "det", "dil", "dilrel")}
pairs_id = []
for sig in SPREADS:
    for _ in range(NPER):
        q = A.rand_pos(rng, 3.0, sig)
        K = A.rand_pos(rng, 3.0, sig)
        pairs_id.append((sig, q, K))
        S, U, delta = A.polar(q, K)
        Am = A.P(A.sqrt_J(q)) @ A.P(A.sqrt_J(K))
        aut = 0.0
        for _ in range(3):
            x, y = rng.standard_normal(DIM), rng.standard_normal(DIM)
            aut = max(aut, tfn(U @ A.jo(x, y) - A.jo(U @ x, U @ y)) / (tfn(x) * tfn(y)))
        res["aut"].append((sig, aut))
        res["ue"].append((sig, tfn(U @ A.E - A.E)))
        res["orth"].append((sig, A.frob(adj(U) @ U - I27)))
        res["aas"].append((sig, A.frob(Am @ adj(Am) - A.P(S)) / A.frob(A.P(S))))
        res["fac"].append((sig, A.frob(Am - A.P(A.sqrt_J(S)) @ U) / A.frob(Am)))
        res["det"].append((sig, abs(A.detJ(np.exp(-delta) * S) - 1.0)))
        cf = (np.log(A.detJ(q)) + np.log(A.detJ(K))) / 3.0
        res["dil"].append((sig, abs(delta - cf)))
        res["dilrel"].append((sig, abs(delta - cf) / max(abs(delta), 1e-300)))


def show(key, label):
    vals = res[key]
    per = ", ".join("sigma=%g: %.1e" % (s, max(v for ss, v in vals if ss == s)) for s in SPREADS)
    print("%-58s max %.1e   (%s)" % (label, max(v for _, v in vals), per))


show("aut", "|U(x o y) - Ux o Uy| / |x||y|  (3 random x,y per pair)")
show("ue", "|U e - e|")
show("orth", "|U* U - I|  (trace-form adjoint)")
show("aas", "|A A* - P(S)| / |P(S)|")
show("fac", "|A - P(S^{1/2}) U| / |A|")
show("det", "|det_J(e^{-delta} S) - 1|")
print("all three thm:polar residuals together: max %.1e"
      % max(max(v for _, v in res[k]) for k in ("aut", "ue", "aas", "det")))

section("cor:dilationsplit  (delta = (log det q + log det K)/3)   same %d pairs" % len(pairs_id))
show("dil", "|delta - (log det_J q + log det_J K)/3|  (absolute)")
show("dilrel", "same, relative to |delta|")

section("prop:symmetries  (U(K,q)U(q,K) = I; U(q^-1,K^-1) = U(q,K))   same %d pairs" % len(pairs_id))
res["swap"], res["inv"] = [], []
for sig, q, K in pairs_id:
    U = U_of(q, K)
    res["swap"].append((sig, A.frob(U_of(K, q) @ U - I27)))
    res["inv"].append((sig, A.frob(U_of(inv_J(q), inv_J(K)) - U)))
show("swap", "|U(K,q) U(q,K) - I|  (trace-form Frobenius)")
show("inv", "|U(q^-1,K^-1) - U(q,K)|")

section("prop:vis  (U(gq,gK) = g U g^-1, g random F_4 element)   same %d pairs" % len(pairs_id))
rng = np.random.default_rng(MASTER)
res["vis"] = []
gres = []
for sig, q, K in pairs_id:
    g = rand_F4(rng)
    gres.append(A.frob(adj(g) @ g - I27))
    U = U_of(q, K)
    res["vis"].append((sig, A.frob(U_of(g @ q, g @ K) - g @ U @ np.linalg.inv(g))))
show("vis", "|U(gq,gK) - g U g^-1|  (trace-form Frobenius)")
print("median %.1e; first draw %.1e; g orthogonal to %.1e"
      % (np.median([v for _, v in res["vis"]]), res["vis"][0][1], max(gres)))

section("prop:shared-frame  (U = I on a shared frame)   100 draws")
rng = np.random.default_rng(MASTER)
sf = []
for _ in range(100):
    g = rand_F4(rng)
    lam = np.exp(rng.standard_normal(3))
    mu = np.exp(rng.standard_normal(3))
    q = g @ np.concatenate([lam, np.zeros(24)])
    K = g @ np.concatenate([mu, np.zeros(24)])
    sf.append(A.frob(U_of(q, K) - I27))
print("q = g diag(lambda), K = g diag(mu), lambda, mu = exp(N(0,1)^3), g random F_4 element")
print("|U(q,K) - I|  (trace-form Frobenius): max %.1e, median %.1e" % (max(sf), np.median(sf)))

section("prop:relspec  (scaling and swap of the relative spectrum)   same %d pairs" % len(pairs_id))
rng = np.random.default_rng(MASTER)


def relspec(q, k):
    return np.sort(A.spectrum(A.P(A.invsqrt_J(q)) @ k))


res["rsc"], res["rsw"] = [], []
for sig, q, K in pairs_id:
    s, t = np.exp(rng.uniform(np.log(0.1), np.log(10.0), 2))
    lam = relspec(q, K)
    res["rsc"].append((sig, np.max(np.abs(relspec(s * q, t * K) - (t / s) * lam) / ((t / s) * lam))))
    res["rsw"].append((sig, np.max(np.abs(relspec(K, q) - np.sort(1.0 / lam)) / np.sort(1.0 / lam))))
show("rsc", "scaling: max_k |lam_k(sq,tK) - (t/s) lam_k| / ((t/s) lam_k)")
show("rsw", "swap: max_k |lam_k(K,q) - 1/lam_k(q,K)| / (1/lam_k)")
print("(s, t log-uniform in [0.1, 10]; eigenvalues sorted; both together max %.1e)"
      % max(max(v for _, v in res["rsc"]), max(v for _, v in res["rsw"])))

# =========================================================== jets
section("thm:parity  (U(s,t) = U(-s,-t) for q = exp(s u), K = exp(t v))   50 draws")
rng = np.random.default_rng(MASTER)
par, par_diag = [], []
for i in range(50):
    u, v = A.rand_V(rng), A.rand_V(rng)
    s, t = rng.uniform(0.05, 2.0, 2)
    Up = U_of(A.exp_J(s * u), A.exp_J(t * v))
    Um = U_of(A.exp_J(-s * u), A.exp_J(-t * v))
    par.append(A.frob(Up - Um))
    eps = s
    Up = U_of(A.exp_J(eps * u), A.exp_J(eps * v))
    Um = U_of(A.exp_J(-eps * u), A.exp_J(-eps * v))
    par_diag.append(A.frob(Up - Um))
print("u, v = rand_V (trace-form unit, traceless); (s,t) ~ U[0.05,2.0]^2")
print("bivariate |U(s,t) - U(-s,-t)|:            max %.1e, median %.1e" % (max(par), np.median(par)))
print("one-parameter s=t=eps |U(eps) - U(-eps)|: max %.1e, median %.1e" % (max(par_diag), np.median(par_diag)))

section("thm:curvature row 1  (residual slope 4; alignment with [L_u,L_v])   10 draws")
rng = np.random.default_rng(MASTER)
EPS = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
slopes, aligns = [], []
for i in range(10):
    u, v = A.rand_V(rng), A.rand_V(rng)
    C = A.L(u) @ A.L(v) - A.L(v) @ A.L(u)
    rr, cos_last = [], None
    for eps in EPS:
        X = A.logm_real(U_of(A.exp_J(eps * u), A.exp_J(eps * v)))
        rr.append(A.frob(X - 0.5 * eps ** 2 * C))
        Xf, Cf = (Gh @ X @ Gi).ravel(), (Gh @ C @ Gi).ravel()
        cos_last = Xf @ Cf / (np.linalg.norm(Xf) * np.linalg.norm(Cf))
    slopes.append(np.polyfit(np.log(EPS), np.log(rr), 1)[0])
    aligns.append(cos_last)
print("eps = %s; slope = least-squares fit of log|Log U - eps^2 [L_u,L_v]/2| on log eps"
      % EPS.tolist())
print("slope: min %.3f, max %.3f, median %.3f" % (min(slopes), max(slopes), np.median(slopes)))
print("alignment cos(Log U, [L_u,L_v]) at eps=%.3f (trace-form Frobenius): min %.6f, max %.6f"
      % (EPS[-1], min(aligns), max(aligns)))

section("thm:curvature row 2  (the grading [p,p] in k: [L_x,L_y] is a derivation)   100 draws")
rng = np.random.default_rng(MASTER)
gd, gder, gskew = [], [], []
for _ in range(100):
    x, y = rng.standard_normal(DIM), rng.standard_normal(DIM)
    C = A.L(x) @ A.L(y) - A.L(y) @ A.L(x)
    gd.append(der_defect(C))
    a, b = rng.standard_normal(DIM), rng.standard_normal(DIM)
    gder.append(tfn(C @ A.jo(a, b) - A.jo(C @ a, b) - A.jo(a, C @ b))
                / (A.frob(C) * tfn(a) * tfn(b)))
    gskew.append(A.frob(adj(C) + C) / A.frob(C))
print("x, y, a, b standard normal in packed coordinates of J")
print("relative distance of [L_x,L_y] from span Der(J):           max %.1e" % max(gd))
print("derivation defect |C(a o b) - Ca o b - a o Cb|/|C||a||b|:  max %.1e" % max(gder))
print("trace-form skewness |C* + C|/|C|:                          max %.1e" % max(gskew))

section("thm:mixedcartan  (the four mixed jets at (e,e))   10 draws")
rng = np.random.default_rng(MASTER)
H = 4e-3


def mixed(f):
    def D(h):
        return (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)
    return (4 * D(H / 2) - D(H)) / 3.0


def cross(a, b):
    def sh(x):
        return A.jo(x, x) - A.tr(x) * x + 0.5 * (A.tr(x) ** 2 - A.tf(x, x)) * A.E
    return sh(a + b) - sh(a) - sh(b)


mj = {"R": [], "trR": [], "PiVR": [], "PiVR_cross": [], "xi": []}
for _ in range(10):
    u, v = A.rand_V(rng), A.rand_V(rng)

    def Rf(s, t):
        qs, kt = A.exp_J(s * u), A.exp_J(t * v)
        return A.P(A.sqrt_J(qs)) @ kt - qs - kt + A.E

    def xif(s, t):
        return A.logm_real(U_of(A.exp_J(s * u), A.exp_J(t * v)))

    jR = mixed(Rf)
    uv = A.jo(u, v)
    ip = A.tf(u, v)
    mj["R"].append(tfn(jR - uv) / tfn(uv))
    mj["trR"].append(abs(A.tr(jR) / 3.0 - ip / 3.0) / abs(ip / 3.0))
    tgt = uv - ip / 3.0 * A.E
    mj["PiVR"].append(tfn(A.PiV(jR) - tgt) / tfn(tgt))
    mj["PiVR_cross"].append(tfn(tgt - 0.5 * A.PiV(cross(u, v))) / tfn(tgt))
    C = 0.5 * (A.L(u) @ A.L(v) - A.L(v) @ A.L(u))
    mj["xi"].append(A.frob(mixed(xif) - C) / A.frob(C))
print("u, v = rand_V; 4-point mixed central difference, Richardson-extrapolated over steps h=%.0e and h/2" % H)
print("d_s d_t R|0        vs u o v:                      max rel. %.1e" % max(mj["R"]))
print("d_s d_t (tr R/3)|0 vs <u,v>/3:                    max rel. %.1e" % max(mj["trR"]))
print("d_s d_t Pi_V R|0   vs u o v - <u,v>e/3:           max rel. %.1e" % max(mj["PiVR"]))
print("   (exact identity u o v - <u,v>e/3 = Pi_V(u x v)/2: max rel. %.1e)" % max(mj["PiVR_cross"]))
print("d_s d_t xi|0       vs [L_u,L_v]/2:                max rel. %.1e" % max(mj["xi"]))
print("all four jets together: max %.1e" % max(max(mj[k]) for k in ("R", "trR", "PiVR", "xi")))

# =========================================================== generic pairs
def angle_clusters(U, tol=1e-7):
    a = np.sort(np.abs(np.angle(np.linalg.eigvals(U))))
    groups = [[a[0]]]
    for x in a[1:]:
        if x - groups[-1][-1] < tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    intra = max(g[-1] - g[0] for g in groups)
    inter = min(groups[i + 1][0] - groups[i][-1] for i in range(len(groups) - 1))
    return groups, intra, inter


def esym(vals, k):
    e = np.zeros(len(vals) + 1, dtype=complex)
    e[0] = 1.0
    for lam in vals:
        e[1:] = e[1:] + lam * e[:-1]
    return e[k]


def generic_block(pairs, polar_fn, label):
    """All generic-pair rows on one list of 400 pairs:
    general position (all), prop:su3 (first 20), cor:stratum (first 40),
    prop:weights and cor:fixthree (all 400), prop:spectralcert (first 200),
    thm:chartest numeric factorizations, cor:tracerec numeric, rem:logdomain (all 400)."""
    print("\n######## sampler: %s; polar factor by %s ########" % (label, polar_fn.__name__))
    Us = [polar_fn(q, K)[1] for q, K in pairs]
    # --- general position and U accuracy
    gp_dims, gp_gaps = [], []
    for q, K in pairs:
        _, dh, gh_ = stab_basis([q, K])
        gp_dims.append(dh)
        gp_gaps.append(gh_)
    print("general position: pair stabilizer dims in f4 (threshold 1e-8) %s; smallest gap %s;"
          " draws not in general position: %d"
          % ({d: gp_dims.count(d) for d in sorted(set(gp_dims))}, lg(min(gp_gaps)),
             sum(d != 8 for d in gp_dims)))
    print("accuracy of U: max |U e - e| %.1e; max |U* U - I| %.1e"
          % (max(tfn(U @ A.E - A.E) for U in Us), max(A.frob(adj(U) @ U - I27) for U in Us)))

    # --- prop:su3
    r_h, r_hh, r_c, g_h, g_hh, g_c, inC, inDer = [], [], [], [], [], [], [], []
    for (q, K), U in list(zip(pairs, Us))[:20]:
        h, dh, gh_ = stab_basis([q, K])
        r_h.append(dh)
        g_h.append(gh_)
        brs = np.array([(a @ b - b @ a).ravel() for a, b in itertools.combinations(h, 2)])
        rr, _, gg = rank_gap(brs, 1e-8)
        r_hh.append(rr)
        g_hh.append(gg)
        M = np.array([np.concatenate([(D @ hj - hj @ D).ravel() for hj in h]) for D in DER]).T
        _, s, vt = np.linalg.svd(M, full_matrices=False)
        rk = int(np.sum(s > 1e-7 * s[0]))
        r_c.append(NDER - rk)
        g_c.append(s[rk - 1] / s[rk])
        Cb = np.array([sum(c * D for c, D in zip(row, DER)).ravel() for row in vt[rk:]])
        X = A.logm_real(U)
        xf = X.ravel()
        inC.append(np.linalg.norm(xf - Cb.T @ (Cb @ xf)) / np.linalg.norm(xf))
        inDer.append(der_defect(X))
    print("prop:su3 (first 20): dim h %s, threshold 1e-8, smallest gap %s" % (sorted(set(r_h)), lg(min(g_h))))
    print("prop:su3 (first 20): dim [h,h] %s, threshold 1e-8, smallest gap %s" % (sorted(set(r_hh)), lg(min(g_hh))))
    print("prop:su3 (first 20): dim C_f(h) %s, threshold 1e-7, smallest gap %s" % (sorted(set(r_c)), lg(min(g_c))))
    print("prop:su3 (first 20): Log U relative distance from C_f(h) max %.1e (from Der(J) max %.1e)"
          % (max(inC), max(inDer)))

    # --- cor:stratum
    trip, gz = [], []
    for U in Us[:40]:
        Ui = np.linalg.inv(U)
        M = np.array([(U @ D @ Ui - D).ravel() for D in DER]).T
        _, s, vt = np.linalg.svd(M, full_matrices=False)
        rk = int(np.sum(s > 1e-7 * s[0]))
        g1 = s[rk - 1] / s[rk]
        z = [sum(c * D for c, D in zip(row, DER)) for row in vt[rk:]]
        dz = len(z)
        brs = np.array([(a @ b - b @ a).ravel() for a, b in itertools.combinations(z, 2)])
        rzz, _, g2 = rank_gap(brs, 1e-7)
        Mc = np.array([np.concatenate([(zi @ zj - zj @ zi).ravel() for zj in z]) for zi in z]).T
        rc, _, g3 = rank_gap(Mc, 1e-7)
        trip.append((dz, rzz, dz - rc))
        gz.append(min(g1, g2, g3))
    print("cor:stratum (first 40): (dim z, dim [z,z], dim Z(z)) at threshold 1e-7 %s; smallest gap"
          " over the three cuts %s" % ({t: trip.count(t) for t in sorted(set(trip))}, lg(min(gz))))

    # --- 400-pair rows
    patt_ok, intra_max, inter_min = 0, 0.0, np.inf
    tij_err, tsum_err = [], []
    fix8, fixg8, fix7, fixg7, minp1, s24, s25, g24 = [], [], [], [], [], [], [], []
    rat = {"det_num/trig": [], "e24_num/trig": [], "poly/trig (det)": [], "poly/trig (e24)": []}
    tr_err, e24v, logdef, maxang = [], [], [], []
    for idx, U in enumerate(Us):
        ev = np.linalg.eigvals(U)
        groups, intra, inter = angle_clusters(U)
        intra_max, inter_min = max(intra_max, intra), min(inter_min, inter)
        sizes = sorted(len(g) for g in groups)
        zero = [len(g) for g in groups if abs(np.mean(g)) < 1e-6]
        ok = sizes == [2, 2, 2, 3, 6, 6, 6] and zero == [3]
        patt_ok += ok
        Mu = Gh @ (U - I27) @ Gi
        r8, s, g8 = rank_gap(Mu, 1e-8)
        r7, _, g7 = rank_gap(Mu, 1e-7)
        fix8.append(DIM - r8)
        fixg8.append(g8)
        fix7.append(DIM - r7)
        fixg7.append(g7)
        if idx < 200:
            minp1.append(np.min(np.abs(ev + 1)))
            s24.append(s[23] / s[0])
            s25.append(s[24] / s[0])
            g24.append(s[23] / s[24])
        logdef.append(der_defect(A.logm_real(U)))
        maxang.append(np.max(np.abs(np.angle(ev))) / np.pi)
        if not ok:
            continue
        six = [np.mean(g) / (2 * np.pi) for g in groups if len(g) == 6]
        two = sorted(np.mean(g) for g in groups if len(g) == 2)
        best = None
        for sg in itertools.product((1, -1), repeat=3):
            tt = np.array(sg) * np.array(six)
            dev = abs(tt.sum() - round(tt.sum()))
            if best is None or dev < best[0]:
                best = (dev, tt)
        tsum_err.append(best[0])
        t = best[1]
        pred = sorted(abs(np.angle(np.exp(2j * np.pi * (t[i] - t[j])))) for i, j in ((0, 1), (0, 2), (1, 2)))
        tij_err.append(max(abs(a - b) for a, b in zip(pred, two)))
        z = np.exp(2j * np.pi * t)
        x, y = z.sum(), (1 / z).sum()
        trig1 = 2.0 ** 27 * np.prod(np.cos(np.pi * t) ** 6) * np.prod(
            [np.cos(np.pi * (t[i] - t[j])) ** 2 for i, j in ((0, 1), (0, 2), (1, 2))])
        trig2 = 2.0 ** 24 * np.prod(np.sin(np.pi * t) ** 6) * np.prod(
            [np.sin(np.pi * (t[i] - t[j])) ** 2 for i, j in ((0, 1), (0, 2), (1, 2))])
        Dl = x ** 2 * y ** 2 - 4 * x ** 3 - 4 * y ** 3 + 18 * x * y - 27
        e24 = esym(ev - 1.0, 24).real
        e24v.append(abs(e24))
        rat["det_num/trig"].append(np.linalg.det(I27 + U) / trig1)
        rat["e24_num/trig"].append(e24 / trig2)
        rat["poly/trig (det)"].append((8 * (2 + x + y) ** 6 * (x * y - 1) ** 2).real / trig1)
        rat["poly/trig (e24)"].append(((x - y) ** 6 * Dl).real / trig2)
        for m in (1, 2, 3):
            pm, qm = (z ** m).sum(), (z ** (-m)).sum()
            tr_err.append(abs(np.trace(np.linalg.matrix_power(U, m)) - (pm * qm + 3 * (pm + qm)).real))
    n = len(Us)
    print("prop:weights row 1: pattern (3,6,6,6,2,2,2), the 3 at angle 0, in %d of %d draws"
          " (|angle| clusters at tolerance 1e-7: largest within-cluster spread %.1e, smallest"
          " between-cluster separation %.1e)" % (patt_ok, n, intra_max, inter_min))
    if tij_err:
        print("prop:weights row 2: max over %d draws of | |2 pi (t_i-t_j)| (wrapped) - multiplicity-2 angle |"
              " = %.1e rad  (sign choice: max |sum t_k - nearest integer| = %.1e)"
              % (len(tij_err), max(tij_err), max(tsum_err)))
    print("cor:fixthree: dim Fix_J U at threshold 1e-8 %s; smallest gap %s"
          % ({d: fix8.count(d) for d in sorted(set(fix8))}, lg(min(fixg8))))
    print("prop:spectralcert row 1 (first 200): dim Fix_J U at threshold 1e-7 %s; smallest gap %s;"
          " min over draws of min_lambda |lambda+1| = %.3f"
          % ({d: fix7[:200].count(d) for d in sorted(set(fix7[:200]))}, lg(min(fixg7[:200])), min(minp1)))
    print("prop:spectralcert row 2 (first 200; U - I in a trace-form orthonormal basis): min sigma_24/sigma_1"
          " = %.3f, max sigma_25/sigma_1 = %.1e, smallest gap sigma_24/sigma_25 %s"
          % (min(s24), max(s25), lg(min(g24))))
    for k, v in rat.items():
        v = np.array(v)
        print("thm:chartest %-16s ratio over %d draws: min %.12f max %.12f (max |ratio-1| %.1e)"
              % (k, len(v), v.min(), v.max(), np.max(np.abs(v - 1))))
    print("   |e24(U-I)| ranges over [%.1e, %.1e]" % (min(e24v), max(e24v)))
    print("cor:tracerec numeric (supplementary): max_{m<=3} |tr U^m - (p_m q_m + 3(p_m+q_m))| = %.1e" % max(tr_err))
    print("rem:logdomain: f-defect |X - Pi_Der X|/|X|, X = real principal log of U: max %.1e over %d draws;"
          " largest |eigen-angle| of U = %.3f pi" % (max(logdef), n, max(maxang)))


section("generic-pair rows: prop:su3, cor:stratum, prop:weights, cor:fixthree, prop:spectralcert,"
        " thm:chartest (numeric), cor:tracerec (numeric), rem:logdomain")
rng = np.random.default_rng(MASTER)
PAIRS_S2 = [(A.rand_pos(rng, 3.0, 2.0), A.rand_pos(rng, 3.0, 2.0)) for _ in range(400)]
rng = np.random.default_rng(MASTER)
FAM = [family_pair(rng) for _ in range(400)]
PAIRS_FAM = [(q, K) for q, K, _ in FAM]
rng = np.random.default_rng(MASTER)
PAIRS_S1 = [(A.rand_pos(rng, 3.0, 1.0), A.rand_pos(rng, 3.0, 1.0)) for _ in range(400)]
generic_block(PAIRS_S1, A.polar, "400 pairs at sigma = 1")
generic_block(PAIRS_S2, A.polar, "400 pairs at sigma = 2 (the spread of the 200-pair experiment of p1checks.py)")
generic_block(PAIRS_FAM, A.polar, "400 pairs from the FIG. 6 polar family, sigma ~ U[0.4,6.5]"
              " (drawn range [%.2f, %.2f])" % (min(f[2] for f in FAM), max(f[2] for f in FAM)))

section("thm:chartest: the two trigonometric factorizations as identities in t (no U involved)")
rng = np.random.default_rng(MASTER)
d1, d2 = [], []
for _ in range(1000):
    t12 = rng.uniform(0.0, 1.0, 2)
    t = np.array([t12[0], t12[1], -t12.sum()])
    z = np.exp(2j * np.pi * t)
    x, y = z.sum(), (1 / z).sum()
    trig1 = 2.0 ** 27 * np.prod(np.cos(np.pi * t) ** 6) * np.prod(
        [np.cos(np.pi * (t[i] - t[j])) ** 2 for i, j in ((0, 1), (0, 2), (1, 2))])
    trig2 = 2.0 ** 24 * np.prod(np.sin(np.pi * t) ** 6) * np.prod(
        [np.sin(np.pi * (t[i] - t[j])) ** 2 for i, j in ((0, 1), (0, 2), (1, 2))])
    Dl = x ** 2 * y ** 2 - 4 * x ** 3 - 4 * y ** 3 + 18 * x * y - 27
    d1.append((8 * (2 + x + y) ** 6 * (x * y - 1) ** 2).real / trig1)
    d2.append(((x - y) ** 6 * Dl).real / trig2)
print("1000 draws (t1,t2) ~ U[0,1)^2, t3 = -t1-t2:")
print("8(2+x+y)^6(xy-1)^2 / [2^27 prod cos^6 prod cos^2]: min %.12f max %.12f (max |ratio-1| %.1e)"
      % (min(d1), max(d1), np.max(np.abs(np.array(d1) - 1))))
print("(x-y)^6 Delta(x,y) / [2^24 prod sin^6 prod sin^2]:  min %.12f max %.12f (max |ratio-1| %.1e)"
      % (min(d2), max(d2), np.max(np.abs(np.array(d2) - 1))))

# U(2) counterexample of rem:logdomain (supplementary)
section("rem:logdomain, supplementary: the U(2) example quoted in the remark")
tt = 0.75 * np.pi
from scipy.linalg import logm as _logm  # noqa: E402
Lg = _logm(np.diag([np.exp(1j * tt), np.exp(2j * tt)]))
print("rem:logdomain U(2) example at t=3pi/4: principal log diag = %s; ratios against diag(i,2i) = %.4f, %.4f"
      % (np.round(np.diag(Lg), 6), (Lg[0, 0] / 1j).real, (Lg[1, 1] / 2j).real))

# =========================================================== cor:tracerec symbolic
section("cor:tracerec  (tr U^m = p_m q_m + 3(p_m+q_m), m <= 3; recurrence) --- sympy")
try:
    import sympy as sp
    z1, z2 = sp.symbols("z1 z2")
    Z = [z1, z2, 1 / (z1 * z2)]
    ev = [sp.Integer(1)] * 3
    for k in range(3):
        ev += [Z[k]] * 3 + [1 / Z[k]] * 3
    ev += [Z[i] / Z[j] for i in range(3) for j in range(3) if i != j]
    print("eigenvalue list from prop:weights: %d entries" % len(ev))
    xs, ys = sum(Z), sum(1 / w for w in Z)
    p = {m: sum(w ** m for w in Z) for m in range(0, 7)}
    qq = {m: sum(w ** (-m) for w in Z) for m in range(0, 7)}
    for m in (1, 2, 3):
        diff = sp.simplify(sp.together(sum(w ** m for w in ev) - (p[m] * qq[m] + 3 * (p[m] + qq[m]))))
        print("m=%d: simplify(tr U^m - (p_m q_m + 3(p_m+q_m))) = %s" % (m, diff))
    for m in range(3, 7):
        diff = sp.simplify(sp.together(p[m] - (xs * p[m - 1] - ys * p[m - 2] + p[m - 3])))
        print("m=%d: simplify(p_m - (x p_{m-1} - y p_{m-2} + p_{m-3})) = %s" % (m, diff))
    T1 = sum(ev)
    s_, r_ = xs + ys, xs * ys
    print("tr U - (r + 3s) = %s" % sp.simplify(sp.together(T1 - (r_ + 3 * s_))))
except ImportError as exc:  # pragma: no cover
    print("SKIP symbolic block:", exc)

# =========================================================== class-feature Jacobian
section("bcor:ceiling, prop:classrank  (4 x 54 Jacobian of tr U^k, k=1..4)")


def trfeat(q, K, polar_fn=A.polar):
    U = polar_fn(q, K)[1]
    out, Um = [], I27
    for _ in range(4):
        Um = Um @ U
        out.append(np.trace(Um))
    return np.array(out)


def jac(f, q, K, h):
    cols = []
    for side in (0, 1):
        for k in range(DIM):
            e = np.zeros(DIM)
            e[k] = h
            a = f(q + e, K) if side == 0 else f(q, K + e)
            b = f(q - e, K) if side == 0 else f(q, K - e)
            cols.append((a - b) / (2 * h))
    return np.array(cols).T


def class_block(pairs, label, polar_fn=A.polar):
    ranks, gaps, s2, s3 = [], [], [], []
    for q, K in pairs:
        Jm = jac(lambda a, b: trfeat(a, b, polar_fn), q, K, 1e-4)
        r, s, g = rank_gap(Jm, 1e-8)
        ranks.append(r)
        gaps.append(s[1] / s[2])
        s2.append(s[1])
        s3.append(s[2] / s[0])
    print("%s: ranks at threshold 1e-8 %s; sigma_2 in [%.3g, %.3g]; sigma_3/sigma_1 <= %.1e;"
          " smallest gap sigma_2/sigma_3 %s"
          % (label, {d: ranks.count(d) for d in sorted(set(ranks))}, min(s2), max(s2), max(s3),
             lg(min(gaps))))


class_block([(q, K) for q, K, _ in FAM[:10]], "first 10 family pairs (sigma ~ U[0.4,6.5]), A.polar      ")
rng = np.random.default_rng(MASTER)
class_block([(A.rand_pos(rng, 3.0, 2.0), A.rand_pos(rng, 3.0, 2.0)) for _ in range(10)],
            "10 pairs at sigma = 2      ")
rng = np.random.default_rng(MASTER)
class_block([(A.rand_pos(rng, 3.0, 1.0), A.rand_pos(rng, 3.0, 1.0)) for _ in range(10)],
            "10 pairs at sigma = 1      ")
rng = np.random.default_rng(MASTER)
class_block([(A.rand_pos(rng, 3.0, 3.0), A.rand_pos(rng, 3.0, 3.0)) for _ in range(10)],
            "10 pairs at sigma = 3      ")
print("(central differences in the 54 packed coordinates of (q,K), step 1e-4)")

# =========================================================== hyp:chart
section("hyp:chart  (3+3+2+2 Jacobian, 10 x 54; eight draws at spreads 0.45..1.00)")


def chart10(q, K):
    lq = np.log(np.sort(A.spectrum(q)))
    lk = np.log(np.sort(A.spectrum(K)))
    rs = np.log(np.sort(A.spectrum(A.P(A.invsqrt_J(q)) @ K)))
    U = U_of(q, K)
    return np.concatenate([lq, lk, [rs[1] - rs[0], rs[2] - rs[1]], [np.trace(U), np.trace(U @ U)]])


rng = np.random.default_rng(MASTER)
rows = []
for sig in np.linspace(0.45, 1.0, 8):
    q, K = A.rand_pos(rng, 3.0, sig), A.rand_pos(rng, 3.0, sig)
    _, dh, _ = stab_basis([q, K])
    out = [sig, dh]
    for h in (1e-4, 1e-3):
        r, s, g = rank_gap(jac(chart10, q, K, h), 1e-7)
        out += [r, s[8] / s[0], s[9] / s[0], g]
    rows.append(out)
    print("sigma=%.3f stab dim %d | h=1e-4: rank %d, s9/s1 %.3f, s10/s1 %.1e, gap %s"
          " | h=1e-3: rank %d, s9/s1 %.3f, s10/s1 %.1e"
          % (out[0], out[1], out[2], out[3], out[4], lg(out[5]), out[6], out[7], out[8]))
print("h=1e-4 summary: ranks %s; min s9/s1 %.3f; max s10/s1 %.1e; smallest gap %s"
      % (sorted(set(r[2] for r in rows)), min(r[3] for r in rows), max(r[4] for r in rows),
         lg(min(r[5] for r in rows))))
print("supplementary spread sweep (first draw of default_rng(20260809) at each spread; does sigma_10"
      " depend on the step h, and on the spread?):")
for sig in (0.45, 1.0, 1.5, 2.0, 3.0, 4.0):
    rng = np.random.default_rng(MASTER)
    q, K = A.rand_pos(rng, 3.0, sig), A.rand_pos(rng, 3.0, sig)
    out = []
    for h in (1e-5, 1e-4, 1e-3, 1e-2):
        r, s, g = rank_gap(jac(chart10, q, K, h), 1e-7)
        out.append("h=%.0e: rank %d, s9/s1 %.1e, s10/s1 %.1e" % (h, r, s[8] / s[0], s[9] / s[0]))
    print("  sigma=%.2f  %s" % (sig, " | ".join(out)))

# =========================================================== sec:boundary
section("sec:boundary  (delta along q = diag(1,1.3,eps) against (log1.3 + log eps + eta)/3)")
rng = np.random.default_rng(MASTER)
K = A.rand_pos(rng, 3.0, 1.0)
ETA = 3.0
print("K = rand_pos(default_rng(20260809), eta=3, sigma=1) (first draw, as fig_plates.fig_boundary);"
      " log det_J K - eta = %.1e" % (np.log(A.detJ(K)) - ETA))
errs, errs2 = [], []
for eps in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5):
    q = np.array([1.0, 1.3, eps] + [0.0] * 24)
    _, _, delta = A.polar(q, K)
    cf = (np.log(1.3) + np.log(eps) + ETA) / 3.0
    S = A.P(A.sqrt_J(q)) @ K
    # second evaluation of delta: log det_J S from the real determinant, det_R P(S) = N(S)^18
    d2 = np.linalg.slogdet(Gh @ A.P(S) @ Gi)[1] / 54.0
    errs.append(abs(delta - cf))
    errs2.append(abs(d2 - cf))
    print("eps=%.0e: delta(A.polar) = %.15f  closed form %.15f  |diff| %.1e;  |det_R P(S)/54 - cf| %.1e"
          % (eps, delta, cf, abs(delta - cf), abs(d2 - cf)))
print("max |delta - closed form| over eps in [1e-5, 1e-1] (four decades): %.1e  (A.polar's delta)" % max(errs))
print("                                   over eps in [1e-4, 1e-1] (three decades): %.1e" % max(errs[:7]))
print("max |delta' - closed form| with delta' = log det_R P(S) / 54, eps in [1e-5,1e-1]: %.1e" % max(errs2))

print("\ntotal runtime %.1f s" % (time.time() - T0))
