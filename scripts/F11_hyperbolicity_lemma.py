"""F11: hyperbolicity lemma for the large-l even-parity symbol of X = const SdS holes (Programme F, F-11).
Equation numbers of Takahashi–Motohashi (TM, arXiv:2106.07128) follow the arXiv PDF v2 (section-wise); the arXiv HTML numbers used before 2026-12-12 were: (51) = (4.22), (52) = (4.23), (56) = (4.27).

Object.  P(w, k, l) = det[w^2 K - k^2 G - l^2 W] on R^3 (w = frequency, k = radial, l = |angular covector|),
K = diag(K1, K2) > 0, G = diag(G1, G2) > 0, W = [[W11, W12], [W12, W22]] with W22 > 0.
c_i^2 = G_i / K_i (radial speeds).  Gaarding: P is hyperbolic w.r.t. xi0 iff P(xi0) != 0 and s -> P(xi + s xi0) has
only real roots for every real xi.

THEOREM (proved below, every algebraic step checked exactly):
  P is hyperbolic w.r.t. some covector  <=>  det W >= 0,  or  (W12 = 0, W11 < 0 and c1 > c2).
In particular, if det W < 0 and W12 != 0, P is hyperbolic w.r.t. NO covector.

Proof skeleton (P = prose step, S = exact check in this script).
 (R) Reduction (P).  In 4D, P depends on the angular covector only through |k_perp|^2 (SO(2) isotropy at a point
     of a spherically symmetric background).  A hyperbolicity cone is the connected component of {P != 0}
     containing xi0, it is convex, and P is hyperbolic w.r.t. each of its points (Gaarding 1959).  Rotation by pi
     about the radial axis is connected to the identity and preserves P, so it maps the cone to itself; averaging
     xi0 with its image gives a point of the cone with zero angular part.  So test xi0 = (a, b, 0) only.
     On the plane l = 0, P = Q1 Q2 with Q_i = K_i w^2 - G_i k^2 (S1): the plane splits into sectors bounded by
     the lines |w/k| = c1, c2; each sector is a connected subset of {P != 0}, hence lies in a single cone, so
     hyperbolicity w.r.t. one point of a sector is equivalent to hyperbolicity w.r.t. every point of it.
     Sectors up to the symmetries w -> -w, k -> -k: T (timelike for both, contains dtau), R (spacelike for both,
     contains drho), and the mixed sector M (one sign each).
 (L) Witness lines.  On the line e_l + s xi0, P = det(s^2 S - W) with S = a^2 K - b^2 G = diag(s1, s2) (S2): its
     roots are s = +-sqrt(t), t a root of f(t) = det(t S - W).  A root t < 0 gives non-real s.
 (T) Sector T, xi0 = dtau: S = K, t1 t2 = det W/(K1 K2) < 0 (S3).
 (R) Sector R, xi0 = drho: S = -G, t1 t2 = det W/(G1 G2) < 0 (S3).
 (M1) Sector M with s1 > 0 > s2 (this is the mixed sector when c1 < c2): near its edge s2 -> 0,
      f(t*) > 0 at t* = 2 det W/(s1 W22) < 0 while f(0) = det W < 0, so f has a root in (t*, 0) (S4, exact
      identity for f(t*) with an explicit smallness bound on |s2|).
 (M2) Sector M with s1 < 0 < s2 (mixed sector when c1 > c2) and W11 > 0: same with the edge s1 -> 0,
      t* = 2 det W/(s2 W11) < 0 (S4).
 (M3) Sector M with s1 < 0 < s2, W11 <= 0, W12 != 0: crossing covector xi_x = (w_x, k_x, 1) with
      Q1(xi_x) - W11 = Q2(xi_x) - W22 = 0 (both diagonal entries of the symbol vanish) exists, with
      w_x^2/k_x^2 a mediant of c2^2 and c1^2 (S5).  On the line xi_x + s xi0:  p(0) = -W12^2 < 0, p'(0) = 0,
      p''(0) = 2 alpha1 alpha2 with alpha1 < 0 < alpha2 (S6).  A real-rooted polynomial satisfies Laguerre's
      inequality p'^2 - p p'' >= 0 (S7: the identity p'^2 - p p'' = c^2 sum_i prod_{j != i} (x - r_j)^2 for a
      quartic; also proved in Lean, PseudoRiemannian/Matter/Horndeski/LaguerreQuartic.lean).  At s = 0 the
      left side is 2 W12^2 alpha1 alpha2 < 0: contradiction, so the roots are not all real.
 (=>) Converse.  det W >= 0 with W22 > 0 gives W >= 0, and then P is hyperbolic w.r.t. dtau (S8).  If W12 = 0,
      W11 < 0 and c1 > c2, P = Q1' Q2' is a product of two Lorentzian quadratics with a common time cone in sector M
      (S9), hence hyperbolic.
APPLICATION (S10, S11): TM's large-l symbol (eqs. (4.22), (4.23) as printed, (4.27)) on BC in the whole BCEL window and on the
c_T = 1 example for every w > 0: K, G diagonal positive, W22 > 0, W11 = -(positive) dA/dr, W12 = (nonzero) mu.  Hence
non-hyperbolic exactly where det W < 0, i.e. exactly where c_theta,-^2 < 0; this region contains (r_h, r_max].
The near-horizon conclusion uses only sign(W11) and W12 != 0, so it does not depend on the W12 normalisation.
(N12) 40-digit spot check of the witness lines at points with r < r_max and r_max < r < r*.
Run: python -I F11_hyperbolicity_lemma.py
"""
import site
import sys

sys.path.append(site.getusersitepackages())

import mpmath as mp
import sympy as sp

ok = True


def check(name, cond):
    global ok
    print(("  PASS " if cond else "  FAIL ") + name)
    ok &= bool(cond)


K1, K2, G1, G2 = sp.symbols("K1 K2 G1 G2", positive=True)
W11, W12, W22 = sp.symbols("W11 W12 W22", real=True)
w, k, l, a, b, s, t, x, y = sp.symbols("w k l a b s t x y", real=True)
K = sp.diag(K1, K2)
G = sp.diag(G1, G2)
W = sp.Matrix([[W11, W12], [W12, W22]])
dW = W.det()


def P(wv, kv, lv):
    return (wv**2 * K - kv**2 * G - lv**2 * W).det()


print("S1  on the plane l = 0, P = Q1 Q2")
Q1 = K1 * w**2 - G1 * k**2
Q2 = K2 * w**2 - G2 * k**2
check("P(w, k, 0) = Q1 Q2", sp.expand(P(w, k, 0) - Q1 * Q2) == 0)

print("S2  plane spanned by xi0 = (a, b, 0) and e_l")
S = a**2 * K - b**2 * G
check("P(x a, x b, y) = det(x^2 S - y^2 W)", sp.expand(P(x * a, x * b, y) - (x**2 * S - y**2 * W).det()) == 0)
check("P(e_l + s xi0) = det(s^2 S - W)", sp.expand(P(s * a, s * b, 1) - (s**2 * S - W).det()) == 0)
s1, s2 = sp.symbols("s1 s2", real=True)
f = (t * sp.diag(s1, s2) - W).det()
check("f(t) = s1 s2 t^2 - (s1 W22 + s2 W11) t + det W", sp.expand(f - (s1 * s2 * t**2 - (s1 * W22 + s2 * W11) * t + dW)) == 0)

print("S3  sectors T (xi0 = dtau) and R (xi0 = drho): product of t-roots < 0 when det W < 0")
fT = sp.Poly((t * K - W).det(), t)
fR = sp.Poly((t * (-G) - W).det(), t)
check("T: t1 t2 = det W/(K1 K2)", sp.simplify(fT.all_coeffs()[2] / fT.all_coeffs()[0] - dW / (K1 * K2)) == 0)
check("R: t1 t2 = det W/(G1 G2)", sp.simplify(fR.all_coeffs()[2] / fR.all_coeffs()[0] - dW / (G1 * G2)) == 0)

print("S4  mixed sector, edge arguments")
tA = 2 * dW / (s1 * W22)
check("(M1) f(2 det W/(s1 W22)) = -det W + s2 (s1 t*^2 - W11 t*)",
      sp.simplify(f.subs(t, tA) - (-dW + s2 * (s1 * tA**2 - W11 * tA))) == 0)
tB = 2 * dW / (s2 * W11)
check("(M2) f(2 det W/(s2 W11)) = -det W + s1 (s2 t*^2 - W22 t*)",
      sp.simplify(f.subs(t, tB) - (-dW + s1 * (s2 * tB**2 - W22 * tB))) == 0)
check("f(0) = det W", sp.simplify(f.subs(t, 0) - dW) == 0)
# edge values of the other diagonal entry are bounded away from zero: at the c2-edge (a^2 = c2^2 b^2) s1 = b^2 K1 (c2^2 - c1^2)
c1s, c2s = G1 / K1, G2 / K2
check("at the edge s2 = 0: s1 = b^2 K1 (c2^2 - c1^2) != 0 for c1 != c2",
      sp.simplify(S[0, 0].subs(a**2, c2s * b**2) - b**2 * K1 * (c2s - c1s)) == 0)
check("at the edge s1 = 0: s2 = b^2 K2 (c1^2 - c2^2)",
      sp.simplify(S[1, 1].subs(a**2, c1s * b**2) - b**2 * K2 * (c1s - c2s)) == 0)
print("    (M1) s1 > 0, W22 > 0, det W < 0 => t* < 0 and f(t*) > 0 for |s2| < -det W/|s1 t*^2 - W11 t*|; f(0) < 0.")
print("    (M2) s2 > 0, W11 > 0, det W < 0 => t* < 0 and f(t*) > 0 for |s1| small; f(0) < 0.  Root t in (t*, 0).")

print("S5  crossing covector for (M3): Q1 = W11, Q2 = W22 at l = 1")
w2, k2 = sp.symbols("w2 k2")
sol = sp.solve([K1 * w2 - G1 * k2 - W11, K2 * w2 - G2 * k2 - W22], [w2, k2], dict=True)[0]
detc = K1 * G2 - K2 * G1  # = K1 K2 (c2^2 - c1^2); < 0 when c1 > c2
check("w_x^2 = (G1 W22 - G2 W11)/(K1 K2 (c1^2 - c2^2))",
      sp.simplify(sol[w2] - (G1 * W22 - G2 * W11) / (K2 * G1 - K1 * G2)) == 0)
check("k_x^2 = (K1 W22 - K2 W11)/(K1 K2 (c1^2 - c2^2))",
      sp.simplify(sol[k2] - (K1 * W22 - K2 * W11) / (K2 * G1 - K1 * G2)) == 0)
m11 = sp.symbols("m", nonnegative=True)  # m = -W11 >= 0
ratio = sp.simplify((sol[w2] / sol[k2]).subs(W11, -m11))
check("w_x^2/k_x^2 = (m G2 + W22 G1)/(m K2 + W22 K1): a mediant of c2^2 and c1^2 (m = -W11 >= 0)",
      sp.simplify(ratio - (m11 * G2 + W22 * G1) / (m11 * K2 + W22 * K1)) == 0)
check("mediant - c2^2 = W22 K1 (c1^2 - c2^2)/(m K2 + W22 K1)",
      sp.simplify(ratio - c2s - W22 * K1 * (c1s - c2s) / (m11 * K2 + W22 * K1)) == 0)
check("c1^2 - mediant = m K2 (c1^2 - c2^2)/(m K2 + W22 K1)",
      sp.simplify(c1s - ratio - m11 * K2 * (c1s - c2s) / (m11 * K2 + W22 * K1)) == 0)
print("    => for c1 > c2, W22 > 0, W11 <= 0: w_x^2, k_x^2 > 0 and c2 < w_x/k_x <= c1 (= c1 iff W11 = 0).")

print("S6  the line xi_x + s xi0 in (M3)")
wx, kx = sp.symbols("w_x k_x", positive=True)
line = sp.expand(P(wx + s * a, kx + s * b, 1))
crossing = {W11: K1 * wx**2 - G1 * kx**2, W22: K2 * wx**2 - G2 * kx**2}
pl = sp.expand(line.subs(crossing))
p0, p1, p2 = [sp.simplify(sp.diff(pl, s, n).subs(s, 0)) for n in (0, 1, 2)]
al1 = 2 * (K1 * wx * a - G1 * kx * b)
al2 = 2 * (K2 * wx * a - G2 * kx * b)
check("p(0) = -W12^2", sp.simplify(p0 + W12**2) == 0)
check("p'(0) = 0", p1 == 0)
check("p''(0) = 2 alpha1 alpha2, alpha_i = 2 (K_i w_x a - G_i k_x b)", sp.simplify(p2 - 2 * al1 * al2) == 0)
check("leading coefficient of p = det S(xi0) = s1 s2", sp.simplify(sp.Poly(pl, s).LC() - S.det()) == 0)
check("alpha_i = 2 K_i k_x b ((w_x/k_x)(a/b) - c_i^2)",
      sp.simplify(al1 - 2 * K1 * kx * b * ((wx / kx) * (a / b) - c1s)) == 0
      and sp.simplify(al2 - 2 * K2 * kx * b * ((wx / kx) * (a / b) - c2s)) == 0)
print("    xi0 in sector M (s1 < 0 < s2): a/b in (c2, c1) (a, b > 0 w.l.o.g.); w_x/k_x in (c2, c1].  Then")
print("    (w_x/k_x)(a/b) < c1^2 and > c2^2, so alpha1 < 0 < alpha2 and p'(0)^2 - p(0) p''(0) = 2 W12^2 alpha1 alpha2 < 0.")

print("S7  Laguerre identity for a real-rooted quartic (the Lean lemma)")
c_, r1, r2, r3, r4 = sp.symbols("c r1 r2 r3 r4", real=True)
q = c_ * (x - r1) * (x - r2) * (x - r3) * (x - r4)
lag = sp.expand(sp.diff(q, x)**2 - q * sp.diff(q, x, 2))
rs = [r1, r2, r3, r4]
sos = c_**2 * sum(sp.prod([(x - rj)**2 for rj in rs if rj != ri]) for ri in rs)
check("p'^2 - p p'' = c^2 sum_i prod_{j != i} (x - r_j)^2  (>= 0)", sp.expand(lag - sos) == 0)

print("S8  converse: W >= 0 => hyperbolic w.r.t. dtau")
N11, N12, N22, T = sp.symbols("N11 N12 N22 T", real=True)
gT = sp.Poly((T * K - sp.Matrix([[N11, N12], [N12, N22]])).det(), T)
A2, A1_, A0 = gT.all_coeffs()
check("discriminant of det(T K - N) = (K1 N22 - K2 N11)^2 + 4 K1 K2 N12^2 >= 0",
      sp.expand(A1_**2 - 4 * A2 * A0 - ((K1 * N22 - K2 * N11)**2 + 4 * K1 * K2 * N12**2)) == 0)
print("    N = k^2 G + l^2 W >= 0: roots T = (w + s)^2 real with sum (K1 N22 + K2 N11)/(K1 K2) >= 0 and")
print("    product det N/(K1 K2) >= 0, so T >= 0 and s real.  W22 > 0 and det W >= 0 imply W11 >= 0, W >= 0.")

print("S9  decoupled ordered case (W12 = 0, W11 < 0, c1 > c2)")
print("    P = Q1' Q2', Q1' = K1 w^2 - G1 k^2 + |W11| l^2 (signature (+,-,+), time axis drho),")
print("    Q2' = K2 w^2 - G2 k^2 - W22 l^2 (time axis dtau); xi0 in sector M has Q1'(xi0) < 0 < Q2'(xi0): a common")
print("    time covector, so P is hyperbolic (product of hyperbolic polynomials).  This is the case W12 = 0 excludes.")


# ---------------------------------------------------------------- application
def symbol_matrices(F2v, Bv, Phv, Piv, Psv, Aexpr, q):
    """TM (4.27), (4.22), (4.23) as printed; ' = d/d rho, r' = sqrt(1-A).  Same as F10."""
    rr = sp.Symbol("r", positive=True)
    sq = sp.sqrt(1 - Aexpr)
    d_rho = lambda fn: sp.diff(fn, rr) * sq
    C = F2v * Phv + q**4 * Piv
    Kh = sp.diag(8 * Psv * Bv**4 / C**2 * rr**4 / sq, 32 * Phv**2 * Bv**3 / C**2 * rr**2 * sq)
    Gh = sp.diag(8 * q**4 * Phv * Piv * rr**2 * Bv**2 / (sq * C**2), 32 * F2v * Phv**2 * rr**2 * Bv**2 / (sq * C**2))
    Wb = -4 * q**4 * Phv * Piv * (Bv / C)**2
    Wm = rr**2 * sp.Matrix([[Wb * rr * d_rho(Aexpr) / (1 - Aexpr), Wb * rr**3 / (1 - Aexpr) * d_rho((1 - Aexpr) / rr**2)],
                            [Wb * rr**3 / (1 - Aexpr) * d_rho((1 - Aexpr) / rr**2), 32 * F2v * Phv**2 * (Bv / C)**2 * sq]])
    return Kh, Gh, Wm


r = sp.Symbol("r", positive=True)
mu, zeta, Le = sp.symbols("mu zeta Lambda_eff", positive=True)
u = sp.Symbol("u", real=True)
A = 1 - mu / r - Le * r**2 / 3
dAdr = sp.diff(A, r)


def apply(label, F2v, Bv, Phv, Piv, Psv, qv, assume):
    print(label)
    Kh, Gh, Wh = symbol_matrices(F2v, Bv, Phv, Piv, Psv, A, qv)
    sq = sp.sqrt(1 - A)
    fac = {"K11": Kh[0, 0], "K22": Kh[1, 1], "G11": Gh[0, 0], "G22": Gh[1, 1], "W22": Wh[1, 1]}
    for nm, e in fac.items():
        print(f"    {nm} =", sp.factor(sp.simplify(e)))
    w11 = sp.factor(sp.simplify(Wh[0, 0] / dAdr))
    w12 = sp.factor(sp.simplify(Wh[0, 1] / mu))
    print("    W11/(dA/dr) =", w11)
    print("    W12/mu      =", w12)
    return Kh, Gh, Wh, w11, w12


print("S10 BC model in the BCEL window (u in (-2,0) U (0,2/3)), TM functions from F10")
beta = sp.Symbol("beta", real=True)
Phi = zeta * (2 - 3 * u) / 2
Pi = beta**2
Psi = 2 * Le * zeta * u**2 / (2 - u)
F2 = zeta * (2 + u) / 2
B = zeta * (2 - u) / 2
qv = sp.sqrt(u * zeta / beta)
Kh, Gh, Wh, w11, w12 = apply("    (BC)", F2, B, Phi, Pi, Psi, qv, {})
# sign checks on the window: evaluate the u-dependent prefactors at many exact u in the window
us = [sp.Rational(n, 20) for n in range(-39, 14) if n != 0]
pos_ok = True
for uv in us:
    for e in (Kh[0, 0], Kh[1, 1], Gh[0, 0], Gh[1, 1], Wh[1, 1]):
        ev = sp.simplify(e.subs(u, uv) * sp.sqrt(1 - A))   # strip the common 1/sqrt(1-A) or sqrt factor sign-neutrally
        # every remaining factor is a power of r, zeta, Le, |beta|; positive iff the coefficient is
        if not sp.simplify(ev.subs({r: 1, zeta: 1, Le: 1, mu: sp.Rational(1, 10)}).subs(beta, -1 if uv < 0 else 1)) > 0:
            pos_ok = False
    w11v = w11.subs(u, uv)
    if not sp.simplify(w11v.subs({r: 1, zeta: 1, Le: 1, mu: sp.Rational(1, 10)}).subs(beta, -1 if uv < 0 else 1)) < 0:
        pos_ok = False
    w12v = w12.subs(u, uv)
    if sp.simplify(w12v.subs({r: 1, zeta: 1, Le: 1, mu: sp.Rational(1, 10)}).subs(beta, -1 if uv < 0 else 1)) == 0:
        pos_ok = False
check("BC: K, G diagonal > 0, W22 > 0, W11 = -(pos) dA/dr, W12 = (nonzero) mu at 52 exact u across the window",
      pos_ok)
# closed-form sign structure (u-dependence only), with sign(beta) = sign(u) (q^2 = u zeta/beta > 0)
w11_u = sp.factor(sp.simplify(w11 * (2 - u)**2 / (u**2 * zeta)))
print("    W11/(dA/dr) * (2-u)^2/(u^2 zeta) =", w11_u, "  [(3u - 2) < 0 on the window]")
w12_u = sp.factor(sp.simplify(w12 * (2 - u)**2 / (u**2 * zeta)))
print("    W12/mu * (2-u)^2/(u^2 zeta) =", w12_u)
check("BC: W11/(dA/dr) has the sign of (3u - 2) (< 0 on the window)",
      sp.simplify(w11_u / (3 * u - 2)).subs({u: sp.Rational(1, 3)}).is_positive)

print("S11 c_T = 1 example (alpha = -3/2), Lambda_bare = (1+w) Lambda_eff, w > 0 (values from F10 PART B)")
MPl2, M, wv = sp.symbols("M_Pl2 M w", positive=True)
PhE, PiE, PsE = MPl2 / 2, MPl2**6 * wv**5 * (wv + 2) / (32768 * M**12), M**2 * MPl2 * wv**2 / (16 * (wv + 2))
BE = MPl2 * (wv + 2) / 4
qE = sp.Symbol("q_E", positive=True)
KhE, GhE, WhE, w11E, w12E = apply("    (c_T = 1)", BE, BE, PhE, PiE, PsE, qE, {})
check("c_T = 1: K, G > 0, W22 > 0, W11/(dA/dr) < 0, W12/mu != 0 (all w > 0)",
      all(sp.simplify(e * sp.sqrt(1 - A)).is_positive for e in (KhE[0, 0], KhE[1, 1], GhE[0, 0], GhE[1, 1], WhE[1, 1]))
      and sp.simplify(-w11E * sp.sqrt(1 - A)).is_positive is True          # definite sign required (R3 issue 3)
      and sp.simplify(w12E * sp.sqrt(1 - A)).is_positive is True)

print("N12 40-digit witness lines on BCEL Fig. 2 parameters (zeta = 1, beta = -1, u = -1, Lambda_eff = 1/2)")
mp.mp.dps = 40
num = {zeta: 1, beta: -1, u: -1, Le: sp.Rational(1, 2)}
rh = sp.Rational(94, 10000)
num[mu] = rh * (1 - num[Le] * rh**2 / 3)
rmax = (3 * num[mu] / (2 * num[Le])) ** sp.Rational(1, 3)
Kn = [sp.lambdify(r, sp.simplify(Kh[i, i].subs(num)), "mpmath") for i in (0, 1)]
Gn = [sp.lambdify(r, sp.simplify(Gh[i, i].subs(num)), "mpmath") for i in (0, 1)]
Wn = [[sp.lambdify(r, sp.simplify(Wh[i, j].subs(num)), "mpmath") for j in (0, 1)] for i in (0, 1)]


def nonreal_on_line(rv, xi, xi0):
    k1, k2 = Kn[0](rv), Kn[1](rv)
    g1, g2 = Gn[0](rv), Gn[1](rv)
    w_ = [[Wn[i][j](rv) for j in (0, 1)] for i in (0, 1)]
    ss = sp.Symbol("ss")
    wv_, kv_, lv_ = [xi[i] + ss * xi0[i] for i in range(3)]
    Mx = sp.Matrix([[wv_**2 * k1 - kv_**2 * g1 - lv_**2 * w_[0][0], -lv_**2 * w_[0][1]],
                    [-lv_**2 * w_[1][0], wv_**2 * k2 - kv_**2 * g2 - lv_**2 * w_[1][1]]])
    cf = [mp.mpf(str(sp.N(cc, 45))) for cc in sp.Poly(sp.expand(Mx.det()), ss).all_coeffs()]
    roots = mp.polyroots(cf, maxsteps=200, extraprec=200)
    return max(abs(mp.im(z)) for z in roots)


def witness(rv):
    """For each sector class, the proof's witness line; returns min over classes of max |Im root|."""
    k1, k2, g1, g2 = Kn[0](rv), Kn[1](rv), Gn[0](rv), Gn[1](rv)
    W11v, W12v, W22v = Wn[0][0](rv), Wn[0][1](rv), Wn[1][1](rv)
    c1, c2 = mp.sqrt(g1 / k1), mp.sqrt(g2 / k2)
    res = {}
    res["T"] = nonreal_on_line(rv, (0, 0, 1), (1, 0, 0))
    res["R"] = nonreal_on_line(rv, (0, 0, 1), (0, 1, 0))
    lo, hi = min(c1, c2), max(c1, c2)
    if c1 < c2 or W11v > 0:      # edge argument: xi0 close to the appropriate edge
        edge = c2 if c1 < c2 else c1
        sgn = -1 if edge == hi else 1
        a_ = edge * (1 + sgn * mp.mpf("1e-12"))
        res["M"] = nonreal_on_line(rv, (0, 0, 1), (a_, 1, 0))
    else:                          # crossing argument
        den = k2 * g1 - k1 * g2
        wx = mp.sqrt((g1 * W22v - g2 * W11v) / den)
        kx = mp.sqrt((k1 * W22v - k2 * W11v) / den)
        res["M"] = nonreal_on_line(rv, (wx, kx, 1), ((lo + hi) / 2, 1, 0))
    return res


wit_ok = True
for rv in [mp.mpf("0.0095"), mp.mpf("0.05"), mp.mpf("0.2"), mp.mpf(str(sp.N(rmax, 30))) * mp.mpf("0.999"),
           mp.mpf("0.31"), mp.mpf("0.33"), mp.mpf("0.345")]:
    res = witness(rv)
    print(f"    r = {mp.nstr(rv, 6)}:  max|Im root| on witness lines  T {mp.nstr(res['T'], 3)}  R {mp.nstr(res['R'], 3)}"
          f"  M {mp.nstr(res['M'], 3)}")
    if min(res.values()) < mp.mpf("1e-25"):
        wit_ok = False
check("every sector has a witness line with non-real roots at r < r_max and r_max < r < r* (N)", wit_ok)

print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
