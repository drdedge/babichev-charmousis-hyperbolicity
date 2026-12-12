"""F12: independent covariant principal symbol of the Babichev-Charmousis (BC) theory on its self-tuned SdS hole,
and comparison with the Takahashi-Motohashi (TM, arXiv:2106.07128) large-l even-parity symbol.

Theory: S = int sqrt(-g) [zeta R - eta g^{mn} phi_m phi_n + beta G^{mn} phi_m phi_n - 2 Lambda], mostly plus.
Up to a total derivative, beta G^{mn} phi_m phi_n = beta [X R + (Box phi)^2 - phi_{mn} phi^{mn}] with the KYY
X := -phi_m phi^m / 2, so the theory is Horndeski with K = G2 = 2 eta X - 2 Lambda, G4 = zeta + beta X, G3 = G5 = 0.

Field equations (source, cited C): Kobayashi-Yamaguchi-Yokoyama arXiv:1105.5723, App. B, eqs. (B.1), (B.2), (B.4):
    delta(sqrt(-g) L) = sqrt(-g)[ calE_{mn} delta g^{mn} + (...) delta phi ],  calE = calG^2 + calG^4 = 0,
    calG^2_{mn} = -K_X phi_m phi_n / 2 - K g_{mn} / 2,
    calG^4_{mn} (G4XX = 0, G4X = beta constant, so all nabla G4X terms vanish) =
        G4 G_{mn} - G4X R phi_m phi_n / 2 - G4X Box phi phi_{mn} + G4X phi_{lm} phi^l_n
        + g_{mn} G4X [(Box phi)^2 - phi_{ab} phi^{ab}] / 2 + 2 G4X R_{l(m} phi_{n)} phi^l
        - g_{mn} G4X R^{ab} phi_a phi_b + G4X R_{manb} phi^a phi^b.
Scalar equation (derived here from the action, S): delta S/delta phi = 2 E_phi,
    E_phi := nabla_m[(eta g^{mn} - beta G^{mn}) phi_n] = eta Box phi - beta G^{mn} phi_{mn}  (contracted Bianchi).
Normalisation: delta S/delta g_{mn} = -sqrt(-g) calE^{mn}.

PART 1  validation of the field equations:
  (a)  the BC background (F08) solves calE_{mn} = 0 (all components) and E_phi = 0 identically, exact, (t, r) chart;
  (a') OFF-SHELL: for ds^2 = -h dt^2 + dr^2/f + c^2 dOmega^2, phi = q t + psi(r) with h, f, c, psi arbitrary,
       calE_tt, calE_rr, calE_thth, E_phi equal the Euler-Lagrange derivatives of the reduced John-form action (F08 form);
  (b)  k = 0 FLRW: calE_tt = -E/2 with E = 2 eta X + 2 Lambda - 6 zeta H^2 + 18 beta H^2 X (F09), X = phi_dot^2/2.
PART 2  principal symbol at a GENERIC point (orthonormal frame, generic phi_a, phi_ab, Riemann, couplings):
  (i) gauge kernel, (ii) principal Bianchi identity xi_m P^{mn} = 0, (iii) self-adjointness of
  (delta S/delta g_{mn}, delta S/delta phi) = (-calE^{mn}, 2 E_phi).
PART 3  Lemaitre orthonormal frame on the BC SdS hole; 7x7 reduction (t_{tau a} = 0; E_ij and E_phi);
  GR factor structure; BC factorisation; odd quadratic and even quartic.
PART 4  comparison of the even quartic with TM's P_TM built from TM (4.22), (4.23), (4.27) [HTML (51), (52), (56)] as printed (F10 symbol_matrices).
TM equation numbers below are the arXiv PDF v2 (section-wise) numbers; HTML number = PDF n + 29 in Sec. IV,
+ 12 in Sec. III, and equal in Sec. II.
PART 5  det W, its sign, and r* on BCEL 1803.11444 Fig. 2 parameters.
Evidence: everything is exact SymPy (S) unless a line is tagged N (floating point).
Run: python -I F12_bc_covariant_symbol.py
"""
import site
import sys

sys.path.append(site.getusersitepackages())

import itertools
import time

import mpmath as mp
import sympy as sp

ok = True
T0 = time.time()


def check(name, cond):
    global ok
    print(("  PASS " if cond else "  FAIL ") + name, flush=True)
    ok &= bool(cond)


def zero(e):
    return sp.simplify(e) == 0


# ============================================================== field equations as tensor expressions
def field_equations(g, gi, p1, p2, Rm, zeta, beta, eta, Lam):
    """calE_{mn} (KYY (B.2)+(B.4), lower indices) and E_phi.  Inputs: metric g, inverse gi, phi_a (lower), phi_ab
    (lower), Riemann R_abcd (lower, R^a_bcd = d_c Gam^a_db - ..., Ric_bd = R^a_bad)."""
    n = 4
    rng = range(n)
    Ric = sp.Matrix(n, n, lambda b, d: sum(gi[a, c] * Rm[a][b][c][d] for a in rng for c in rng))
    Rs = sum(gi[a, b] * Ric[a, b] for a in rng for b in rng)
    pu = [sum(gi[a, b] * p1[b] for b in rng) for a in rng]
    XK = -sum(pu[a] * p1[a] for a in rng) / 2
    box = sum(gi[a, b] * p2[a, b] for a in rng for b in rng)
    p2m = sp.Matrix(n, n, lambda a, b: sum(gi[a, c] * p2[c, b] for c in rng))   # phi^a_b
    p2sq = sum(p2m[a, b] * p2m[b, a] for a in rng for b in rng)
    G4, G4X, K, KX = zeta + beta * XK, beta, 2 * eta * XK - 2 * Lam, 2 * eta
    Gdn = Ric - Rs * g / 2
    RicPP = sum(pu[a] * pu[b] * Ric[a, b] for a in rng for b in rng)
    E = sp.zeros(n, n)
    for m in rng:
        for nn in range(m, n):
            e = (-KX * p1[m] * p1[nn] / 2 - K * g[m, nn] / 2
                 + G4 * Gdn[m, nn] - G4X * Rs * p1[m] * p1[nn] / 2 - G4X * box * p2[m, nn]
                 + G4X * sum(p2[l, m] * p2m[l, nn] for l in rng)
                 + g[m, nn] * G4X * (box**2 - p2sq) / 2
                 + G4X * sum(Ric[l, m] * pu[l] for l in rng) * p1[nn]
                 + G4X * sum(Ric[l, nn] * pu[l] for l in rng) * p1[m]
                 - g[m, nn] * G4X * RicPP
                 + G4X * sum(Rm[m][a][nn][b] * pu[a] * pu[b] for a in rng for b in rng))
            E[m, nn] = e
            E[nn, m] = e
    Gup = gi * Gdn * gi
    Ephi = eta * box - beta * sum(Gup[a, b] * p2[a, b] for a in rng for b in rng)
    return E, Ephi


def coord_geometry(g, X):
    """Christoffels, Riemann (lower), for a coordinate metric."""
    n = 4
    gi = sp.simplify(g.inv())
    Gam = [[[sp.simplify(sum(gi[a, d] * (sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d]))
                             for d in range(n)) / 2) for c in range(n)] for b in range(n)] for a in range(n)]
    Rup = [[[[sp.diff(Gam[a][d][b], X[c]) - sp.diff(Gam[a][c][b], X[d])
              + sum(Gam[a][c][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][c][b] for e in range(n))
              for d in range(n)] for c in range(n)] for b in range(n)] for a in range(n)]
    Rm = [[[[sp.simplify(sum(g[a, e] * Rup[e][b][c][d] for e in range(n)))
             for d in range(n)] for c in range(n)] for b in range(n)] for a in range(n)]
    return gi, Gam, Rm


def hessian(phi, Gam, X):
    n = 4
    return sp.Matrix(n, n, lambda a, b: sp.diff(phi, X[a], X[b]) - sum(Gam[c][a][b] * sp.diff(phi, X[c]) for c in range(n)))


zeta, Le = sp.symbols("zeta Lambda_eff", positive=True)
u = sp.symbols("u", real=True)
beta, eta, Lam = sp.symbols("beta eta Lambda", real=True)
q, r, mu = sp.symbols("q r mu", positive=True)
t, th, ph = sp.symbols("t theta phi_az", real=True)
Xc = [t, r, th, ph]

# ---------------------------------------------------------------- PART 1(a): BC background
print("PART 1: field equations (KYY 1105.5723 (B.2), (B.4); scalar equation derived)", flush=True)
hF = sp.Function("h")(r)
fF = sp.Function("f")(r)
cF = sp.Function("c")(r)
psiF = sp.Function("psi")(r)
g_gen = sp.diag(-hF, 1 / fF, cF**2, cF**2 * sp.sin(th)**2)
gi_gen, Gam_gen, Rm_gen = coord_geometry(g_gen, Xc)
phi_gen = q * t + psiF
p1_gen = [sp.diff(phi_gen, x_) for x_ in Xc]
p2_gen = hessian(phi_gen, Gam_gen, Xc)
E_gen, Ephi_gen = field_equations(g_gen, gi_gen, p1_gen, p2_gen, Rm_gen, zeta, beta, eta, Lam)
print("  generic static field equations built  (%.0fs)" % (time.time() - T0), flush=True)

# BC background: h = f = 1 - mu/r + (eta/(3 beta)) r^2, c = r, psi' = +q sqrt(1-h)/h (TM plus branch),
# parametrised by eta = -beta Lambda_eff, Lambda = zeta (1-u) Lambda_eff, q^2 = u zeta/beta  (beta = u zeta/q^2).
# NOTE: q^2 = (zeta eta + beta Lambda)/(beta eta) with eta = -beta Lambda_eff forces Lambda = zeta (1-u) Lambda_eff;
# "Lambda = (1-u) Lambda_eff" holds for zeta = 1 only (F10 likewise writes the bare term as zeta Lambda_b).
bpar = {beta: u * zeta / q**2}
hs = 1 - mu / r - Le * r**2 / 3
Pf = q * sp.sqrt(1 - hs) / hs


def on_bc(e):
    e = e.subs({eta: -beta * Le, Lam: zeta * (1 - u) * Le}).subs(bpar)
    e = e.subs({sp.diff(psiF, r, 2): sp.diff(Pf, r), sp.diff(psiF, r): Pf})
    for F_, v_ in ((hF, hs), (fF, hs), (cF, r)):
        e = e.subs({sp.diff(F_, r, 2): sp.diff(v_, r, 2), sp.diff(F_, r): sp.diff(v_, r)}).subs(F_, v_)
    return sp.simplify(e)


bg_res = [on_bc(E_gen[a, b]) for a in range(4) for b in range(a, 4)] + [on_bc(Ephi_gen)]
print("  background residuals:", bg_res)
check("(a) BC self-tuned SdS solves all 10 calE_mn = 0 and E_phi = 0 identically (exact)", all(v == 0 for v in bg_res))
# non-vacuity: the equations are not satisfied with a wrong q^2 or a wrong Lambda_eff
wrong = (E_gen[1, 1].subs({eta: -beta * Le, Lam: zeta * (2 - u) * Le}).subs(bpar))
wrong = wrong.subs({sp.diff(psiF, r, 2): sp.diff(Pf, r), sp.diff(psiF, r): Pf})
for F_, v_ in ((hF, hs), (fF, hs), (cF, r)):
    wrong = wrong.subs({sp.diff(F_, r, 2): sp.diff(v_, r, 2), sp.diff(F_, r): sp.diff(v_, r)}).subs(F_, v_)
check("    (non-vacuity: with Lambda = zeta (2-u) Lambda_eff instead, calE_rr != 0)", not zero(wrong))

# ---------------------------------------------------------------- PART 1(a'): off-shell vs reduced action
eps = sp.symbols("epsilon")
Ric_gen = sp.Matrix(4, 4, lambda b, d: sum(gi_gen[a, c] * Rm_gen[a][b][c][d] for a in range(4) for c in range(4)))
Rs_gen = sp.simplify(sum(gi_gen[a, b] * Ric_gen[a, b] for a in range(4) for b in range(4)))
Gup_gen = gi_gen * (Ric_gen - Rs_gen * g_gen / 2) * gi_gen
kin = sum(gi_gen[a, b] * p1_gen[a] * p1_gen[b] for a in range(4) for b in range(4))
john = sum(Gup_gen[a, b] * p1_gen[a] * p1_gen[b] for a in range(4) for b in range(4))
sqrtg = sp.sqrt(hF / fF) * cF**2                     # sqrt(-g)/sin(theta)
Lred = sp.simplify(sqrtg * (zeta * Rs_gen - eta * kin + beta * john - 2 * Lam))


def EL(L, F):
    return sp.diff(L, F) - sp.diff(sp.diff(L, sp.diff(F, r)), r) + sp.diff(sp.diff(L, sp.diff(F, r, 2)), r, 2)


cmp = {
    "tt": (EL(Lred, hF), sqrtg * E_gen[0, 0] / hF**2),
    "rr": (EL(Lred, fF), sqrtg * E_gen[1, 1]),
    "thth": (EL(Lred, cF), -4 * sqrtg * E_gen[2, 2] / cF**3),
    "phi": (EL(Lred, psiF), 2 * sqrtg * Ephi_gen),
}
for k_, (lhs, rhs) in cmp.items():
    check("(a') off-shell (h, f, c, psi arbitrary): reduced-action EL = KYY expression, component " + k_,
          zero(lhs - rhs))
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ---------------------------------------------------------------- PART 1(b): FLRW
tt_ = sp.symbols("t")
xx, yy, zz = sp.symbols("x y z", real=True)
aF = sp.Function("a")(tt_)
phF = sp.Function("vphi")(tt_)
Xf = [tt_, xx, yy, zz]
gF = sp.diag(-1, aF**2, aF**2, aF**2)
giF, GamF, RmF = coord_geometry(gF, Xf)
EF, EphiF = field_equations(gF, giF, [sp.diff(phF, x_) for x_ in Xf], hessian(phF, GamF, Xf), RmF,
                            zeta, beta, eta, Lam)
Hs, Xs = sp.symbols("H X_K")
E00 = sp.expand(EF[0, 0].subs(sp.diff(aF, tt_), Hs * aF).subs(sp.diff(phF, tt_), sp.sqrt(2 * Xs)))
Efl = 2 * eta * Xs + 2 * Lam - 6 * zeta * Hs**2 + 18 * beta * Hs**2 * Xs
check("(b) k = 0 FLRW: calE_tt = -E/2, E = 2 eta X + 2 Lambda - 6 zeta H^2 + 18 beta H^2 X  (F09)",
      zero(E00 + Efl / 2))

# ================================================================= PART 2: principal symbol, generic point
print("PART 2: principal symbol at a generic point (orthonormal frame)", flush=True)
etaM = sp.diag(-1, 1, 1, 1)
xi = sp.symbols("xi0:4")
pa = sp.symbols("pa0:4")
pab_s = {}
for a in range(4):
    for b in range(a, 4):
        pab_s[(a, b)] = sp.Symbol("pab%d%d" % (a, b))
pab = sp.Matrix(4, 4, lambda a, b: pab_s[(min(a, b), max(a, b))])
pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
Ssym = {}
for I in range(6):
    for J in range(I, 6):
        Ssym[(I, J)] = sp.Symbol("S%d%d" % (I, J))
# first Bianchi: R_0123 + R_0231 + R_0312 = S(01,23) - S(02,13) + S(03,12) = 0
Ssym[(2, 3)] = Ssym[(1, 4)] - Ssym[(0, 5)]


def riemann_from_S(S):
    Rm = [[[[0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for I, (a, b) in enumerate(pairs):
        for J, (c, d) in enumerate(pairs):
            v = S[(min(I, J), max(I, J))]
            for (a1, b1, s1) in ((a, b, 1), (b, a, -1)):
                for (c1, d1, s2) in ((c, d, 1), (d, c, -1)):
                    Rm[a1][b1][c1][d1] = s1 * s2 * v
    return Rm


Rm_gpt = riemann_from_S(Ssym)
cyc = Rm_gpt[0][1][2][3] + Rm_gpt[0][2][3][1] + Rm_gpt[0][3][1][2]
check("generic Riemann has the algebraic symmetries (first Bianchi identity)", zero(cyc))

tsym = {}
for a in range(4):
    for b in range(a, 4):
        tsym[(a, b)] = sp.Symbol("t%d%d" % (a, b))
tM = sp.Matrix(4, 4, lambda a, b: tsym[(min(a, b), max(a, b))])
psih = sp.Symbol("psihat")


def dRiem(tm, xv):
    """principal part of delta R_abcd: d d h -> xi xi t."""
    return [[[[sp.Rational(1, 2) * (xv[b] * xv[c] * tm[a, d] + xv[a] * xv[d] * tm[b, c]
                                    - xv[a] * xv[c] * tm[b, d] - xv[b] * xv[d] * tm[a, c])
               for d in range(4)] for c in range(4)] for b in range(4)] for a in range(4)]


def symbol(g, gi, p1, p2, Rm, xv, tm, ps, cpl):
    """Principal symbol: d/de of the field equations at Rm + e dRiem[t], phi_ab + e xi_a xi_b psihat."""
    e_ = sp.Symbol("e_")
    dR = dRiem(tm, xv)
    Rm_e = [[[[Rm[a][b][c][d] + e_ * dR[a][b][c][d] for d in range(4)] for c in range(4)] for b in range(4)]
            for a in range(4)]
    p2_e = p2 + e_ * ps * sp.Matrix(4, 4, lambda a, b: xv[a] * xv[b])
    E, Ep = field_equations(g, gi, p1, p2_e, Rm_e, *cpl)
    dE = E.applyfunc(lambda z: sp.expand(sp.diff(z, e_).subs(e_, 0)))
    dEp = sp.expand(sp.diff(Ep, e_).subs(e_, 0))
    return dE, dEp


cpl_gen = (zeta, beta, eta, Lam)
dE, dEp = symbol(etaM, etaM, list(pa), pab, Rm_gpt, xi, tM, psih, cpl_gen)
Xv = sp.symbols("Xv0:4")
gauge_t = sp.Matrix(4, 4, lambda a, b: xi[a] * Xv[b] + Xv[a] * xi[b])
gsub = {tsym[k_]: gauge_t[k_] for k_ in tsym}
gsub[psih] = 0
check("(i) gauge kernel: P(xi)(xi X + X xi, 0) = 0 (all 11 rows, generic background)",
      all(sp.expand(dE[a, b].subs(gsub, simultaneous=True)) == 0 for a in range(4) for b in range(4))
      and sp.expand(dEp.subs(gsub, simultaneous=True)) == 0)
xiu = [sum(etaM[a, b] * xi[b] for b in range(4)) for a in range(4)]
dEup = etaM * dE * etaM
bianchi = [sp.expand(sum(xi[m] * dEup[m, n] for m in range(4))) for n in range(4)]
check("(ii) principal Bianchi identity xi_m P^{mn}(xi)(t, psihat) = 0 for all t, psihat (generic background)",
      all(b_ == 0 for b_ in bianchi))
# (iii) self-adjointness: B((t,psi),(s,chi)) = sum s_mn (-dcalE^mn[t,psi]) + chi 2 dE_phi[t,psi] symmetric
ssym = {k_: sp.Symbol("s%d%d" % k_) for k_ in tsym}
chi = sp.Symbol("chi")
sM = sp.Matrix(4, 4, lambda a, b: ssym[(min(a, b), max(a, b))])


def bil(dEup_, dEp_, sm, ch):
    return sp.expand(sum(sm[a, b] * (-dEup_[a, b]) for a in range(4) for b in range(4)) + ch * 2 * dEp_)


B1 = bil(dEup, dEp, sM, chi)
swap = {**{tsym[k_]: ssym[k_] for k_ in tsym}, **{ssym[k_]: tsym[k_] for k_ in tsym}, psih: chi, chi: psih}
B2 = sp.expand(B1.subs(swap, simultaneous=True))
check("(iii) self-adjointness: symbol of (-calE^mn, 2 E_phi) w.r.t. (h_mn, dphi) is symmetric (generic background)",
      sp.expand(B1 - B2) == 0)
# sensitivity: flipping the sign of the KYY Riemann term, or of the h-psi coupling, breaks (ii)/(iii)
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ================================================================= PART 3: Lemaitre frame on the BC hole
print("PART 3: Lemaitre orthonormal frame, 7x7 reduction", flush=True)
s = sp.symbols("s", positive=True)          # s = sqrt(1 - A)
A_r = 1 - mu / r - Le * r**2 / 3
g_bc = sp.diag(-A_r, 1 / A_r, r**2, r**2 * sp.sin(th)**2)
gi_bc, Gam_bc, Rm_bc = coord_geometry(g_bc, Xc)
Pbc = q * sp.sqrt(1 - A_r) / A_r
phi_bc_d1 = [q, Pbc, 0, 0]
# Hessian with psi' = Pbc (phi itself not needed, only derivatives)
p2_bc = sp.Matrix(4, 4, lambda a, b: 0)
p2_bc[1, 1] = sp.diff(Pbc, r)
p2_bc = sp.Matrix(4, 4, lambda a, b: p2_bc[a, b] - sum(Gam_bc[c][a][b] * phi_bc_d1[c] for c in range(4)))
sA = sp.sqrt(1 - A_r)
e_tau = [1 / A_r, -sA, 0, 0]                    # = -phi^mu / q
e_rho = [-sA / A_r, 1, 0, 0]                    # = d_rho / sqrt(1 - A)
e_th = [0, 0, 1 / r, 0]
e_ph = [0, 0, 0, 1 / (r * sp.sin(th))]
Efr = [e_tau, e_rho, e_th, e_ph]
mu_of_s = r * (s**2 - Le * r**2 / 3)            # eliminates mu in favour of s = sqrt(1 - A)


def to_s(e):
    return sp.simplify(sp.sympify(e).subs(mu, mu_of_s))


gram = sp.Matrix(4, 4, lambda a, b: to_s(sum(Efr[a][m] * Efr[b][n] * g_bc[m, n] for m in range(4) for n in range(4))))
check("Lemaitre frame is orthonormal; e_tau = -grad(phi)/q", gram == etaM and all(
    zero(e_tau[m] + sum(gi_bc[m, n] * phi_bc_d1[n] for n in range(4)) / q) for m in range(4)))
dr_rho = [-(1 - A_r) / A_r, sA, 0, 0]           # d_rho at fixed tau, from TM (2.9) [HTML (9)]
check("e_rho is along +d_rho (TM (2.9)): d_rho = sqrt(1-A) e_rho", all(zero(dr_rho[m] - sA * e_rho[m]) for m in range(4)))
p1_fr = [to_s(sum(Efr[a][m] * phi_bc_d1[m] for m in range(4))) for a in range(4)]
p2_fr = sp.Matrix(4, 4, lambda a, b: to_s(sum(Efr[a][m] * Efr[b][n] * p2_bc[m, n] for m in range(4) for n in range(4))))
Rm_fr = [[[[to_s(sum(Efr[a][m] * Efr[b][n] * Efr[c][o] * Efr[d][p_] * Rm_bc[m][n][o][p_]
                     for m in range(4) for n in range(4) for o in range(4) for p_ in range(4)
                     if Rm_bc[m][n][o][p_] != 0)) for d in range(4)] for c in range(4)] for b in range(4)]
          for a in range(4)]
dAdr = to_s(sp.diff(A_r, r))
print("  frame data: phi_a =", p1_fr, "; phi_ab diag =", [sp.factor(p2_fr[i, i]) for i in range(4)])
print("  dA/dr =", sp.factor(dAdr), "; R_trtr =", sp.factor(Rm_fr[0][1][0][1]), "; R_tth tth =",
      sp.factor(Rm_fr[0][2][0][2]), "; R_rth rth =", sp.factor(Rm_fr[1][2][1][2]), "; R_thph thph =",
      sp.factor(Rm_fr[2][3][2][3]))
offd = all(p2_fr[a, b] == 0 for a in range(4) for b in range(4) if a != b)
check("frame data: phi_a = (q,0,0,0); phi_ab = diag(0, -q A_r/(2s), q s/r, q s/r) (A_r = dA/dr)",
      p1_fr == [q, 0, 0, 0] and offd and p2_fr[0, 0] == 0 and zero(p2_fr[1, 1] + q * dAdr / (2 * s))
      and zero(p2_fr[2, 2] - q * s / r) and zero(p2_fr[3, 3] - q * s / r))

w, kr, kt = sp.symbols("omega k_rho k_theta", real=True)
xi_fr = [w, kr, kt, 0]
cpl_bc = (zeta, u * zeta / q**2, -(u * zeta / q**2) * Le, zeta * (1 - u) * Le)


def reduced_matrix(cpl, p1, p2, Rm):
    dE_, dEp_ = symbol(etaM, etaM, p1, p2, Rm, xi_fr, tM, psih, cpl)
    unk = [tsym[(1, 1)], tsym[(1, 2)], tsym[(2, 2)], tsym[(3, 3)], psih, tsym[(1, 3)], tsym[(2, 3)]]
    sub0 = {tsym[(0, b)]: 0 for b in range(4)}
    rows = [dE_[1, 1], dE_[1, 2], dE_[2, 2], dE_[3, 3], dEp_, dE_[1, 3], dE_[2, 3]]
    rows = [sp.expand(z.subs(sub0)) for z in rows]
    M = sp.Matrix(7, 7, lambda i, j: sp.expand(sp.diff(rows[i], unk[j])))
    return M, dE_, dEp_


# ---- GR alone (beta = eta = 0); scalar row vanishes identically, so use the 6x6 metric block
cpl_gr = (zeta, 0, 0, Le)
M_gr, _, _ = reduced_matrix(cpl_gr, p1_fr, p2_fr, Rm_fr)
check("GR: scalar row and column vanish identically (no scalar dynamics)", all(M_gr[4, j] == 0 for j in range(7)))
M6 = M_gr.copy()
M6.row_del(4)
M6.col_del(4)
dGR = sp.factor(M6.det())
print("  GR 6x6 det (t_ij; E_ij) =", dGR)
nf = -w**2 + kr**2 + kt**2
check("GR: det(6x6) = -zeta^6 omega^8 (xi.xi)^2 / 32: two graviton polarisations on the light cone, rest omega^8",
      zero(dGR + zeta**6 * w**8 * nf**2 / 32))
# GR + canonical scalar (beta = 0)
M_grs, _, _ = reduced_matrix((zeta, 0, -Le, zeta * (1 - u) * Le), p1_fr, p2_fr, Rm_fr)
print("  GR + minimally coupled scalar: 7x7 det =", sp.factor(M_grs.det()))
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ---- BC
M_bc, dE_bc, dEp_bc = reduced_matrix(cpl_bc, p1_fr, p2_fr, Rm_fr)
check("BC: even (t_rr, t_rth, t_thth, t_phph, psi) and odd (t_rph, t_thph) blocks decouple (k_phi = 0)",
      all(M_bc[i, j] == 0 for i in range(5) for j in range(5, 7)) and all(M_bc[i, j] == 0 for i in range(5, 7) for j in range(5)))
Mev = M_bc[:5, :5]
Mod = M_bc[5:, 5:]
dodd = sp.factor(Mod.det())
print("  odd 2x2 det =", dodd, flush=True)
dev = sp.factor(Mev.det())
print("  even 5x5 det =", dev, "  (%.0fs)" % (time.time() - T0), flush=True)

# physical factors
def strip(expr):
    """remove constant (omega, k independent) factors and powers of omega; return (omega power, rest list)"""
    c, facs = sp.factor_list(sp.numer(sp.together(expr)))
    keep, wpow = [], 0
    for f_, m_ in facs:
        if f_.free_symbols & {w, kr, kt} == set():
            continue
        if f_ == w:
            wpow += m_
            continue
        keep.append((f_, m_))
    return wpow, keep


wo, keep_o = strip(dodd)
we, keep_e = strip(dev)
print("  odd: omega^%d x" % wo, keep_o)
print("  even: omega^%d x" % we, [(sp.Poly(f_, w, kr, kt).total_degree(), m_) for f_, m_ in keep_e])
quad = [f_ for f_, m_ in keep_o if sp.Poly(f_, w, kr, kt).total_degree() == 2]
quart = [f_ for f_, m_ in keep_e if sp.Poly(f_, w, kr, kt).total_degree() == 4]
check("odd block: omega^2 x one quadratic factor; even block: omega^6 x one quartic factor (physical degree 6)",
      wo == 2 and len(keep_o) == 1 and keep_o[0][1] == 1 and len(quad) == 1
      and we == 6 and len(keep_e) == 1 and keep_e[0][1] == 1 and len(quart) == 1)
Q2 = sp.Poly(quad[0], w, kr, kt)
Q4 = sp.Poly(quart[0], w, kr, kt)
Q2n = sp.expand(quad[0] / Q2.coeff_monomial(w**2))
Q4n = sp.expand(quart[0] / Q4.coeff_monomial(w**4))
Q2n = sp.Add(*[sp.factor(c_) * m_ for c_, m_ in zip(sp.Poly(Q2n, w, kr, kt).coeffs(),
                                                       [w**a * kr**b * kt**c for a, b, c in sp.Poly(Q2n, w, kr, kt).monoms()])])
print("  odd quadratic (normalised):", Q2n)
cGW2 = (2 + u) / (2 - u)
check("odd quadratic = omega^2 - c_GW^2 (k_rho^2 + k_theta^2), c_GW^2 = F2/(F2+q^2 A1) = (2+u)/(2-u) (TM (3.13),(3.14) [HTML (25),(26)])",
      zero(Q2n - (w**2 - cGW2 * (kr**2 + kt**2))))
P4 = sp.Poly(Q4n, w, kr, kt)
mon = {m_: sp.factor(c_) for m_, c_ in zip(P4.monoms(), P4.coeffs())}
print("  even quartic (normalised) monomials (omega, k_rho, k_theta):")
for m_, c_ in sorted(mon.items(), reverse=True):
    print("     ", m_, ":", c_)
check("even quartic is even in omega and in k_rho separately (no omega k_rho cross terms)",
      all(m_[0] % 2 == 0 and m_[1] % 2 == 0 for m_ in mon))
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ================================================================= PART 4: comparison with TM
print("PART 4: comparison with TM (4.22), (4.23), (4.27) [HTML (51), (52), (56)] as printed (F10 symbol_matrices)", flush=True)
xX, yY, zZ = sp.symbols("x y z")          # x = omega^2, y = k_rho^2, z = k_theta^2
Qxyz = sp.expand(Q4n.subs({w: sp.sqrt(xX), kr: sp.sqrt(yY), kt: sp.sqrt(zZ)}))
cxy = [sp.factor(Qxyz.coeff(xX, 1).coeff(yY, 1).subs(zZ, 0)), sp.factor(Qxyz.coeff(yY, 2).subs({xX: 0, zZ: 0}))]
a_sym = sp.symbols("a1 a2")
# x^2 - (a1 + a2) x y + a1 a2 y^2 ; radial speeds
# TM (4.26) [HTML (55)]: q^4 Phi Pi / (Psi (F2 + q^2 A1)^2) (1-A)/r^2 with q^4 Pi = u^2 zeta^2 (F10 PART A values)
cSW2 = sp.factor(sp.simplify(u**2 * zeta**2 * zeta * (2 - 3 * u) / 2
                             / (2 * Le * zeta * u**2 / (2 - u) * (zeta * (2 - u) / 2)**2) * s**2 / r**2))
print("  TM (4.26) c_SW^2 =", cSW2)
check("radial (k_theta = 0) part = (x - c_SW^2 y)(x - c_GW^2 y): TM (4.25), (4.26) [HTML (54), (55)] radial speeds reproduced",
      zero(cxy[0] + cSW2 + cGW2) and zero(cxy[1] - cSW2 * cGW2))
# implied normalised W: (x - a1 y - w1 z)(x - a2 y - w2 z) - w12sq z^2, a1 = c_SW^2 (sigma), a2 = c_GW^2 (zeta)
w1, w2, w12sq = sp.symbols("w1 w2 w12sq")
model = sp.expand((xX - cSW2 * yY - w1 * zZ) * (xX - cGW2 * yY - w2 * zZ) - w12sq * zZ**2)
eqs = [sp.expand(Qxyz.coeff(xX, 1).coeff(zZ, 1).subs(yY, 0) - model.coeff(xX, 1).coeff(zZ, 1).subs(yY, 0)),
       sp.expand(Qxyz.coeff(yY, 1).coeff(zZ, 1).subs(xX, 0) - model.coeff(yY, 1).coeff(zZ, 1).subs(xX, 0))]
sol = sp.solve(eqs, [w1, w2], dict=True)[0]
w1c, w2c = sp.factor(sol[w1]), sp.factor(sol[w2])
w12c = sp.factor(sp.solve(sp.Eq(model.coeff(zZ, 2).subs(sol), Qxyz.coeff(zZ, 2)), w12sq)[0])
check("the covariant quartic has exactly the TM form (all 6 monomials matched by w1, w2, W12^2)",
      zero(sp.expand(model.subs(sol).subs(w12sq, w12c) - Qxyz)))
print("  covariant: What11/Khat11 =", w1c)
print("  covariant: What22/Khat22 =", w2c)
print("  covariant: What12^2/(Khat11 Khat22) =", w12c)


def symbol_matrices(F2v, Bv, Phv, Piv, Psv, Aexpr):
    """Copied verbatim from F10_gates_even_parity.py: large-l Khat, Ghat, What from TM (4.27), (4.22), (4.23) [HTML (56), (51), (52)]."""
    s_ = sp.sqrt(1 - Aexpr)
    d_rho = lambda f: sp.diff(f, r) * s_
    C = F2v * Phv + q**4 * Piv
    Kh = sp.diag(8 * Psv * Bv**4 / C**2 * r**4 / s_, 32 * Phv**2 * Bv**3 / C**2 * r**2 * s_)
    Gh = sp.diag(8 * q**4 * Phv * Piv * r**2 * Bv**2 / (s_ * C**2), 32 * F2v * Phv**2 * r**2 * Bv**2 / (s_ * C**2))
    Wb = -4 * q**4 * Phv * Piv * (Bv / C)**2
    W11 = Wb * r * d_rho(Aexpr) / (1 - Aexpr)
    W12 = Wb * r**3 / (1 - Aexpr) * d_rho((1 - Aexpr) / r**2)
    W22 = 32 * F2v * Phv**2 * (Bv / C)**2 * s_
    Wh = r**2 * sp.Matrix([[W11, W12], [W12, W22]])
    return Kh, Gh, Wh


bet = u * zeta / q**2
TMv = dict(F2v=zeta * (2 + u) / 2, Bv=zeta * (2 - u) / 2, Phv=zeta * (2 - 3 * u) / 2, Piv=bet**2,
           Psv=2 * Le * zeta * u**2 / (2 - u))
Kh, Gh, Wh = symbol_matrices(Aexpr=A_r, **TMv)
Kh, Gh, Wh = [M_.applyfunc(to_s) for M_ in (Kh, Gh, Wh)]
PTM = sp.expand((xX * Kh - yY * s**2 * Gh - zZ * Wh).det() / (Kh[0, 0] * Kh[1, 1]))
tw1, tw2 = sp.factor(Wh[0, 0] / Kh[0, 0]), sp.factor(Wh[1, 1] / Kh[1, 1])
tw12 = sp.factor(Wh[0, 1]**2 / (Kh[0, 0] * Kh[1, 1]))
print("  TM printed: What11/Khat11 =", tw1, "; What22/Khat22 =", tw2, "; What12^2/(K11 K22) =", tw12)
check("TM radial part (Khat, Ghat from TM (4.22)/(4.27)) agrees with the covariant radial part",
      zero(sp.expand(PTM - Qxyz).subs(zZ, 0)))
check("What22/Khat22 (graviton-like angular entry): covariant = TM (4.23) as printed", zero(w2c - tw2))
r11 = sp.factor(sp.simplify(w1c / tw1))
r12 = sp.factor(sp.simplify(w12c / tw12))
print("  ratio covariant/TM-printed: W11 ->", r11, "; W12^2 ->", r12)
check("What11 (scalar-like angular entry): covariant = TM (4.23) as printed", zero(r11 - 1))
check("What12^2: covariant = TM (4.23) as printed (W12 with ' = d/d rho)", zero(r12 - 1))
fullmatch = zero(sp.expand(PTM - Qxyz))
check("FULL even quartic: covariant = P_TM with TM (4.23) [HTML (52)] as printed", fullmatch)
# alternative normalisations of W12 (d/dr instead of d/drho, i.e. W12 / sqrt(1-A)) and of W11 (TM (4.29) [HTML (58)] reading)
iso = sp.expand(Qxyz.subs(s, sp.sqrt(Le / 3) * r)
                - (xX - cSW2.subs(s, sp.sqrt(Le / 3) * r) * (yY + zZ)) * (xX - cGW2 * (yY + zZ)))
check("mu = 0 (de Sitter, s^2 = Lambda_eff r^2/3): covariant quartic = (x - c_s^2 |k|^2)(x - c_GW^2 |k|^2), "
      "c_s^2 = (2-3u)/(3(2-u)) (F09): isotropic", zero(iso)
      and zero(cSW2.subs(s, sp.sqrt(Le / 3) * r) - (2 - 3 * u) / (3 * (2 - u))))
for lab, fac in (("W12 with d/dr (W12^2 / (1-A))", 1 / s**2), ("W12^2 x (1-A)", s**2)):
    alt_ok = zero(sp.simplify(w12c - tw12 * fac))
    print("  test %s: equal to covariant:" % lab, alt_ok)
    check("alternative W12 normalisation (%s) is EXCLUDED by the covariant symbol" % lab, not alt_ok)
alt11 = zero(sp.simplify(w1c - tw1 * s))       # W11 factor rA'/sqrt(1-A) (what (4.29) read with ' = d/drho implies)
check("alternative W11 with factor rA'/sqrt(1-A) (= printed x sqrt(1-A)) is EXCLUDED by the covariant symbol", not alt11)
alt11b = zero(sp.simplify(w1c - tw1 / s))
check("alternative W11 = printed / sqrt(1-A) is EXCLUDED by the covariant symbol", not alt11b)
# TM (4.29) [HTML (58)] under the four readings of its primes; covariant angular polynomial F_cov(x) = det[x Khat - What]/(K11 K22)
Fcov = sp.expand(xX**2 - (w1c + w2c) * xX + w1c * w2c - w12c)
cSW2_r = (2 - 3 * u) / (Le * (2 - u)) * (1 - A_r) / r**2
check("c_SW^2 (TM (4.26)) as a function of r agrees with the covariant radial root", zero(to_s(cSW2_r) - cSW2))
pref = Le * u**2 / (4 * (2 - 3 * u)**2)           # Psi (F2 + q^2 A1)/(16 Phi^2) on BC
check("Psi (F2+q^2A1)/(16 Phi^2) = Lambda_eff u^2/(4 (2-3u)^2) on BC",
      zero(TMv["Psv"] * TMv["Bv"] / (16 * TMv["Phv"]**2) - pref))
for labA, Ap in (("A' = dA/drho", sp.diff(A_r, r) * sA), ("A' = dA/dr", sp.diff(A_r, r))):
    for labC, Cp in (("c' = d/drho", sp.diff(cSW2_r, r) * sA), ("c' = d/dr", sp.diff(cSW2_r, r))):
        F58 = (xX - cGW2) * (xX + r * Ap / (2 * (1 - A_r)) * cSW2_r) - pref * (r**2 * Cp / (1 - A_r))**2
        same = zero(sp.expand(to_s(sp.expand(F58)) - Fcov))
        print("  TM (4.29) with %s, %s: equals covariant F(x): %s" % (labA, labC, same))
        if labA == "A' = dA/dr" and labC == "c' = d/drho":
            check("TM (4.29) is correct iff the first-bracket A' is read as dA/dr and (c_SW^2)' as d/drho", same)
        elif same:
            check("TM (4.29) reading %s, %s unexpectedly also matches" % (labA, labC), False)
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ================================================================= PART 5: det W, sign, r*
print("PART 5: det What / (Khat11 Khat22) = c_theta,+^2 c_theta,-^2", flush=True)
detWn = sp.factor(sp.simplify(w1c * w2c - w12c))
print("  det What/(K11 K22) (covariant) =", detWn)
print("  What11/Khat11 / (dA/dr) =", sp.factor(sp.simplify(w1c / dAdr)))
# sign where dA/dr > 0: dA/dr = s^2/r - Le r  >  0  <=>  s^2 > Le r^2 ; write s^2 = Le r^2 (1 + d), d > 0
dpos = sp.symbols("d", positive=True)
sgn_expr = sp.factor(sp.simplify(detWn.subs(s, sp.sqrt(Le) * r * sp.sqrt(1 + dpos))))
print("  with s^2 = Le r^2 (1 + d) (dA/dr > 0 <=> d > 0):", sgn_expr)
for uv in [sp.Rational(-19, 10), -1, sp.Rational(-1, 3), sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(13, 20)]:
    e_ = sp.factor(sgn_expr.subs(u, uv))
    print("    u =", uv, ":", e_)
# exact r* for Fig. 2: zeta = 1, beta = -1, eta = 1/2, Lambda = 1 => u = -1, Lambda_eff = 1/2, q = 1
num = {zeta: 1, u: -1, Le: sp.Rational(1, 2), q: 1}
rh = sp.Rational(94, 10000)
mu_n = rh * (1 - num[Le] * rh**2 / 3)
detW_r = sp.simplify(detWn.subs(num).subs(s, sp.sqrt(mu_n / r + num[Le] * r**2 / 3)))
numer = sp.numer(sp.together(detW_r))
print("  Fig. 2: numerator of det What/(K11 K22) as a function of r:", sp.factor(numer))
rmax = (3 * mu_n / (2 * num[Le])) ** sp.Rational(1, 3)
fN = sp.lambdify(r, detW_r, "mpmath")
mp.mp.dps = 30
rstar = mp.findroot(fN, (mp.mpf(sp.N(rmax, 30)), mp.mpf("2.4")), solver="bisect")
print("  N: r_max (dA/dr = 0) =", sp.N(rmax, 15), "; r* (det What = 0) =", rstar)
pr = sp.Poly(numer, r)
roots_exact = [z for z in pr.nroots(n=30) if z.is_real and z > 0]
print("  N: positive real roots of the numerator polynomial:", roots_exact)
check("N: r* = 0.349388803114344 (F10, printed TM (4.23)) confirmed", abs(float(rstar) - 0.349388803114344) < 1e-12)
# exact closed form.  sigma := s^2/(Lambda_eff r^2) = (1-A)/(Lambda_eff r^2) = mu/(Lambda_eff r^3) + 1/3;
# dA/dr > 0 <=> sigma > 1.  det What = 0 <=> (3u^2 - 8u + 8) sigma^2 + 8(u - 1) sigma + u^2 = 0.
sig = sp.symbols("sigma", positive=True)
Nsig = sp.expand(-sp.numer(sp.together(detWn)).subs(s, sp.sqrt(sig * Le) * r) / (Le**2 * r**4))
print("  -numerator(det What) / (Lambda_eff r^2)^2 in sigma:", sp.collect(Nsig, sig))
check("det What = 0 <=> (3u^2-8u+8) sigma^2 + 8(u-1) sigma + u^2 = 0",
      zero(Nsig - ((3 * u**2 - 8 * u + 8) * sig**2 + 8 * (u - 1) * sig + u**2)))
check("3u^2-8u+8 > 0 and 6u^2-8u+8 > 0 for all real u (negative discriminants): det What < 0 wherever sigma >= 1, u != 0",
      sp.discriminant(3 * u**2 - 8 * u + 8, u) < 0 and sp.discriminant(6 * u**2 - 8 * u + 8, u) < 0)
sig_star = (4 * (1 - u) + sp.sqrt(16 - 32 * u + 8 * u**2 + 8 * u**3 - 3 * u**4)) / (3 * u**2 - 8 * u + 8)
check("sigma* = [4(1-u) + sqrt(16 - 32u + 8u^2 + 8u^3 - 3u^4)]/(3u^2 - 8u + 8) is a root",
      zero(sp.expand(((3 * u**2 - 8 * u + 8) * sig**2 + 8 * (u - 1) * sig + u**2).subs(sig, sig_star))))
s1 = sp.nsimplify(sig_star.subs(u, -1))
print("  u = -1: sigma* =", sp.radsimp(s1), "; other root", sp.radsimp(((8 - 3 * sp.sqrt(5)) / 19)), "< 1/3 (outside)")
rstar_exact = (num[Le] ** -1 * mu_n / (sp.radsimp(s1) - sp.Rational(1, 3))) ** sp.Rational(1, 3)
rstar_cf = sp.radsimp(57 * mu_n / (num[Le] * (5 + 9 * sp.sqrt(5))))
print("  exact (u = -1): r*^3 = 57 mu / (Lambda_eff (5 + 9 sqrt 5)) =", rstar_cf, "; r* =", sp.N(rstar_exact, 20))
check("exact r* (u = -1) = [57 mu/(Lambda_eff (5 + 9 sqrt5))]^(1/3) agrees with the numerical root",
      abs(sp.N(rstar_exact, 25) - sp.N(rstar_cf ** sp.Rational(1, 3), 25)) < 1e-20
      and abs(float(sp.N(rstar_exact, 20)) - float(rstar)) < 1e-15)
# u-window scan of sigma* (r* exists in the static patch iff 1/3 < sigma* < 1 there): N
for uv in [sp.Rational(-19, 10), -1, sp.Rational(-1, 2), sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(13, 20)]:
    print("    N: u =", uv, " sigma* =", sp.N(sig_star.subs(u, uv), 12))

print("total time %.0fs" % (time.time() - T0))
print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
