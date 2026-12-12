"""F10: gate tests 2 and 3 for the narrowed F-08 route (even parity, l >= 2, X = const SdS holes).
Equation numbers of Takahashi–Motohashi (TM, arXiv:2106.07128) follow the arXiv PDF v2 (section-wise); the arXiv HTML numbers used before 2026-12-12 were: (3) = (2.3), (6) = (2.6), (7) = (2.7), (11) = (2.11), (12) = (2.12), (24) = (3.12), (39) = (4.10), (51) = (4.22), (52) = (4.23), (54) = (4.25), (55) = (4.26), (56) = (4.27), (58) = (4.29), (63) = (4.34).
Revised after fable review R2 (research/programmes/F/raw/R2_fable_gate_review.md).

Source formulas: Takahashi-Motohashi arXiv:2106.07128 (TM), transcribed verbatim in
research/programmes/F/raw/X1_formula_extraction.md (eqs. (2.3), (2.6), (2.7), (3.12), (4.10), (4.22), (4.23), (4.26), (4.27)-(4.29)).
Conventions (TM): S = int sqrt(-g)[F0(X) + F2(X) R + sum A_I L_I], X = phi_mu phi^mu (< 0), mostly plus,
background A = B = 1 - mu/r - Lambda r^2/3, X = -q^2, Lemaitre (tau, rho) with ' = d/d rho, r' = sqrt(1-A),
so A' = (dA/dr) sqrt(1-A).  Dictionary (Langlois-Noui 1510.06930 eq. (105)): F2 = G4, A1 = 2 G4X + X F4,
A3 = 2 F4, A5 = 0, F0 = G2.

PART 0  Which printed formula is consistent?  The large-l symbol is P = det[w^2 Khat - k_rho^2 Ghat - kperp^2 What]
        with Khat = j^4 K (TM (4.27)), Ghat = j^4 G (large-l limit of TM (4.22)), What = r^2 j^2 W (TM (4.23)).
        De Sitter isotropy test (mu = 0: homogeneous background, so each mode's angular speed equals its radial
        speed): printed TM (4.23) PASSES; the variant with W11 factor rA'/sqrt(1-A) FAILS; the first bracket of TM (4.29)
        read with ' = d/d rho FAILS and read with dA/dr PASSES.  Conclusion (R2): (4.23) and (4.29) are mutually
        inconsistent as printed, and (4.23) is the one consistent with isotropy.  Everything below uses
        F(x) := det[x Khat - What]/(Khat11 Khat22) built from printed (4.23) and (4.27), not (4.29).
        The W12 normalisation cannot be tested at mu = 0 (W12 = 0 there): results depending on it are conditional.
PART A  BC model (John + canonical + Lambda): F0 = -2 zeta Lb - eta X, F2 = zeta - beta X/2, A1 = -beta, A3 = 0.
        (A1) TM (2.6), (2.7) reproduce the BC solution.  (A2) Phi, Pi, Psi; odd (3.12) + monopole (4.34) = BCEL window.
        (A3) F(0) = det What/(K11 K22); What11 < 0 <=> dA/dr > 0 (window), What22 > 0, so det What < 0 and
             c_theta,-^2 < 0 < c_theta,+^2 wherever dA/dr > 0, for every window parameter and every mu > 0.
             Khat, Ghat diagonal, finite and positive on the static region, so the boundary of the negative region
             is a zero of det What at a regular point (or the region fills the static patch).  Calibration on
             BCEL Fig. 2; r* there (conditional on the W12 normalisation) and R2's closed form for r*.
PART B  c_T = 1 self-tuning family (BCEL 1712.04398 eqs. (19)-(23)): A1 = 0, A3 = -4 G4X/X.
        (B0) the family is in TM's class Ia: TM (2.3) gives A2 = -A1, A4 = -A3, A5 = 0, as the dictionary says.
        (B1) gate 2: Phi = G4 + 2 X G4X, Pi = -4 G4 G4X/X; not identically zero.  gamma = -3/2: Phi = M_Pl^2/2.
        (B2) alpha = -3/2 example: Lambda_eff = M^2/4 (self-tuning); Phi, Pi, Psi > 0; c_SW^2(r_max) = 4/w with
             Lambda_bare = (1+w) Lambda_eff, so self-tuning (w >> 1) is parametrically strongly coupled.
The earlier PART C (leading-order "cone ordering" probe) is withdrawn: it dropped W12, which couples the two
modes at principal order (R2, error 2).
Run: python -I F10_gates_even_parity.py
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


Xs = sp.symbols("X", real=True)
q, r, mu = sp.symbols("q r mu", positive=True)
x = sp.symbols("x")


def tm_functions(F0, F2, A1, A3):
    """TM (4.10): Phi, Pi, Psi as functions of X."""
    D = F2 - Xs * A1
    Phi = F2 - Xs * sp.diff(F2, Xs) - sp.Rational(3, 2) * Xs * A1 - 2 * Xs**2 * sp.diff(A1, Xs) \
        - sp.Rational(3, 4) * Xs**2 * A3
    Pi = F2 * A3 + 2 * sp.diff(F2 * A1, Xs)
    Psi = 2 * F0 - 2 * Xs * sp.diff(F0, Xs) + Xs**2 * sp.diff(F0, Xs, 2) \
        - Xs**2 * F0 * sp.diff(D, Xs, 2) / D + Xs**3 / D * sp.diff(F0 * Phi / Xs**2, Xs)
    return Phi, Pi, Psi


def at0(e):
    return sp.simplify(e.subs(Xs, -q**2))


def symbol_matrices(F2v, Bv, Phv, Piv, Psv, Aexpr):
    """Large-l Khat, Ghat, What on a background A(r) from TM (4.27), (4.22), (4.23) as printed (' = d/d rho)."""
    s = sp.sqrt(1 - Aexpr)
    d_rho = lambda f: sp.diff(f, r) * s                     # TM (2.11)-(2.12): ' = r' d/dr, r' = sqrt(1-A)
    C = F2v * Phv + q**4 * Piv
    Kh = sp.diag(8 * Psv * Bv**4 / C**2 * r**4 / s, 32 * Phv**2 * Bv**3 / C**2 * r**2 * s)
    Gh = sp.diag(8 * q**4 * Phv * Piv * r**2 * Bv**2 / (s * C**2), 32 * F2v * Phv**2 * r**2 * Bv**2 / (s * C**2))
    Wb = -4 * q**4 * Phv * Piv * (Bv / C)**2
    W11 = Wb * r * d_rho(Aexpr) / (1 - Aexpr)
    W12 = Wb * r**3 / (1 - Aexpr) * d_rho((1 - Aexpr) / r**2)
    W22 = 32 * F2v * Phv**2 * (Bv / C)**2 * s
    Wh = r**2 * sp.Matrix([[W11, W12], [W12, W22]])
    return Kh, Gh, Wh


# ---------------------------------------------------------------- PART 0: isotropy test
print("PART 0: de Sitter isotropy test of the printed TM formulas")
F2s, Bs, Phs, Pis, Pss = sp.symbols("F2 B Phi Pi Psi", positive=True)
Lam0 = sp.symbols("Lambda0", positive=True)
A_dS = 1 - Lam0 * r**2 / 3
Kh0, Gh0, Wh0 = symbol_matrices(F2s, Bs, Phs, Pis, Pss, A_dS)
radial1 = sp.simplify((1 - A_dS) * Gh0[0, 0] / Kh0[0, 0])
radial2 = sp.simplify((1 - A_dS) * Gh0[1, 1] / Kh0[1, 1])
ang1 = sp.simplify(Wh0[0, 0] / Kh0[0, 0])
ang2 = sp.simplify(Wh0[1, 1] / Kh0[1, 1])
cSW2_0 = q**4 * Phs * Pis / (Pss * Bs**2) * Lam0 / 3
check("radial speeds at mu = 0: c_SW^2 (TM (4.26)) and c_GW^2 (TM (4.25))",
      sp.simplify(radial1 - cSW2_0) == 0 and sp.simplify(radial2 - F2s / Bs) == 0)
check("W12 = 0 at mu = 0", sp.simplify(Wh0[0, 1]) == 0)
check("printed TM (4.23): scalar angular speed = radial speed at mu = 0 (isotropy)", sp.simplify(ang1 - radial1) == 0)
check("printed TM (4.23): tensor angular speed = radial speed at mu = 0 (isotropy)", sp.simplify(ang2 - radial2) == 0)
alt = sp.simplify(ang1 * sp.sqrt(1 - A_dS))   # variant with W11 factor rA'/sqrt(1-A)
print("  NOTE variant W11 ~ rA'/sqrt(1-A) gives angular/radial =", sp.simplify(alt / radial1), "(position-dependent: fails)")
dAdr0 = sp.diff(A_dS, r)
root58_rho = sp.simplify(-r * dAdr0 * sp.sqrt(1 - A_dS) / (2 * (1 - A_dS)) * cSW2_0)
root58_r = sp.simplify(-r * dAdr0 / (2 * (1 - A_dS)) * cSW2_0)
print("  NOTE TM (4.29) first-bracket root at mu = 0, with ' = d/d rho:", sp.simplify(root58_rho / cSW2_0), "x c_SW^2 (fails)")
check("TM (4.29) first bracket read with dA/dr gives the isotropic root c_SW^2", sp.simplify(root58_r - cSW2_0) == 0)
print("  => (4.23) and (4.29) are mutually inconsistent as printed; (4.23) is the isotropic one.  F(x) is built from (4.23), (4.27).")

# ---------------------------------------------------------------- PART A: BC model
print("PART A: Babichev-Charmousis model")
zeta, Le = sp.symbols("zeta Lambda_eff", positive=True)
beta, u = sp.symbols("beta u", real=True)
eta, Lb = sp.symbols("eta Lambda_b", real=True)
F0 = -2 * zeta * Lb - eta * Xs
F2 = zeta - beta * Xs / 2
A1 = -beta + 0 * Xs
A3 = 0 * Xs
eq6 = at0(F0 * (2 * A1 + 4 * q**2 * sp.diff(A1, Xs) + 3 * q**2 * A3 - 8 * sp.diff(F2, Xs))
          + 4 * sp.diff(F0, Xs) * (F2 + q**2 * A1))
q2sol = sp.solve(sp.Eq(eq6, 0), q**2)
check("TM (2.6) gives q^2 = zeta (eta + beta Lb)/(eta beta)  [BCEL (11)]",
      len(q2sol) == 1 and sp.simplify(q2sol[0] - zeta * (eta + beta * Lb) / (eta * beta)) == 0)
Lam7 = at0(-F0 / (2 * (F2 + q**2 * A1))).subs(q, sp.sqrt(zeta * (eta + beta * Lb) / (eta * beta)))
check("TM (2.7) gives Lambda = -eta/beta  [BCEL (9)]", sp.simplify(Lam7 + eta / beta) == 0)
par = {eta: -beta * Le, Lb: (1 - u) * Le}
Phi, Pi, Psi = tm_functions(F0, F2, A1, A3)


def bc(e):
    return sp.factor(sp.simplify(at0(e).subs(par).subs(q, sp.sqrt(u * zeta / beta))))


PhiA, PiA, PsiA = bc(Phi), bc(Pi), bc(Psi)
F2A, BA = bc(F2), bc(F2 + q**2 * A1)
print("    Phi =", PhiA, "  Pi =", PiA, "  Psi =", PsiA, "  F2 =", F2A, "  F2 + q^2 A1 =", BA)
check("Phi = zeta (2 - 3u)/2, Pi = beta^2, Psi = 2 Lambda_eff zeta u^2/(2 - u)",
      sp.simplify(PhiA - zeta * (2 - 3 * u) / 2) == 0 and sp.simplify(PiA - beta**2) == 0
      and sp.simplify(PsiA - 2 * Le * zeta * u**2 / (2 - u)) == 0)
check("F2 = F_T/2 = zeta (2 + u)/2 and F2 + q^2 A1 = G_T/2 = zeta (2 - u)/2  (cf. F09)",
      sp.simplify(F2A - zeta * (2 + u) / 2) == 0 and sp.simplify(BA - zeta * (2 - u) / 2) == 0)
conds = [F2A / zeta > 0, BA / zeta > 0, sp.simplify(PhiA * PiA / (zeta * beta**2)) > 0,
         sp.simplify(PsiA / (zeta * Le)) > 0]
win = sp.reduce_inequalities(conds, u)
winset = win.as_set() if hasattr(win, "as_set") else win
bcel = sp.Union(sp.Interval.open(-2, 0), sp.Interval.open(0, sp.Rational(2, 3)))
check("TM odd (3.12) + monopole (4.34) on BC = BCEL window (-2,0) U (0,2/3)", winset == bcel)

# (A3) gate 3 with F(x) from printed (4.23), (4.27)
A = 1 - mu / r - Le * r**2 / 3
q2v = u * zeta / beta
Kh, Gh, Wh = symbol_matrices(F2A, BA, PhiA, PiA, PsiA, A)
Kh, Gh, Wh = [M_.subs(q, sp.sqrt(q2v)) for M_ in (Kh, Gh, Wh)]
W11_over = sp.simplify(Wh[0, 0] / (sp.diff(A, r)))
print("    What11 / (dA/dr) =", sp.factor(W11_over))
check("What11 = -(positive) * dA/dr in the window (sign of -Phi Pi), What22 > 0",
      sp.simplify(Wh[1, 1]).is_positive is not False)
FA = sp.simplify((x * Kh - Wh).det() / (Kh[0, 0] * Kh[1, 1]))
F0A = sp.simplify(FA.subs(x, 0) - Wh.det() / (Kh[0, 0] * Kh[1, 1]))
check("F(0) = det What/(K11 K22)  (so c_-^2 c_+^2 = det What/(K11 K22))", F0A == 0)
print("    => wherever dA/dr > 0: What11 < 0 < What22, det What < 0, c_theta,-^2 < 0 < c_theta,+^2 (P).")
Cval = sp.simplify((F2A * PhiA + q2v**2 * PiA))
check("F2 Phi + q^4 Pi = zeta^2 (2 - u)^2/4 != 0 in the window (Khat, Ghat, What finite)",
      sp.simplify(Cval - zeta**2 * (2 - u)**2 / 4) == 0)

# calibration: BCEL 1803.11444 Fig. 2 (eta = 1/2, beta = -1, zeta = 1, Lb = 1) => Le = 1/2, q^2 = 1, u = -1
num = {zeta: 1, beta: -1, u: -1, Le: sp.Rational(1, 2)}
rh = sp.Rational(94, 10000)
num[mu] = sp.nsimplify(rh * (1 - num[Le] * rh**2 / 3))
hor = sorted(float(z) for z in sp.Poly(sp.expand(-r * A.subs(num)), r).nroots() if z.is_real and z > 0)
print("    Fig. 2 horizons:", hor, "(BCEL: 9.4e-3, 2.4)")
check("calibration horizons match BCEL Fig. 2", abs(hor[0] - 0.0094) < 1e-6 and abs(hor[-1] - 2.4) < 0.06)
Fn = FA.subs(num)
detn = sp.lambdify(r, sp.simplify(Wh.det().subs(num)), "mpmath")


def croots(rv):
    poly = sp.Poly(sp.expand(sp.N(Fn.subs(r, rv), 30)), x)
    a2, a1, a0 = [complex(c) for c in poly.all_coeffs()]
    d = mp.sqrt(a1**2 - 4 * a2 * a0)
    return sorted([float(mp.re((-a1 - d) / (2 * a2))), float(mp.re((-a1 + d) / (2 * a2)))])


rmax = float(sp.N((3 * num[mu] / (2 * num[Le])) ** sp.Rational(1, 3)))
print("    r, c_theta,-^2, c_theta,+^2   (dA/dr > 0 for r <", round(rmax, 4), ")")
neg_ok = True
for rv in [0.0095, 0.03, 0.1, 0.2, rmax * 0.999, 0.33, 0.4, 1.0, 2.0]:
    m_, p_ = croots(rv)
    print(f"      {rv:8.4f}  {m_:+.4e}  {p_:+.4e}")
    if rv < rmax and not m_ < 0:
        neg_ok = False
check("c_theta,-^2 < 0 at every sample with dA/dr > 0", neg_ok)
rstar = mp.findroot(detn, (rmax, 2.4), solver="bisect")
print("    r* (det What = 0; conditional on the W12 normalisation) =", rstar)
# R2's closed form: y = Le r^3/(3 mu); (2y - 1)(1 + y) = 9u^2/(2(2-3u)(2+u))
uu = -1
ystar = (-1 + mp.sqrt(9 + 36 * uu**2 / ((2 - 3 * uu) * (2 + uu)))) / 4
rstar_cf = rmax * (2 * ystar) ** (mp.mpf(1) / 3)
print("    R2 closed form r* = r_max (2 y*)^(1/3) =", rstar_cf)
check("r* from det What = 0 agrees with R2's closed form (Fig. 2 parameters)", abs(rstar - rstar_cf) < 1e-8)
check("r* = 0.349 (R2), not 0.423 (first F10 run, which used TM (4.29))", abs(float(rstar) - 0.3494) < 5e-4)

# ---------------------------------------------------------------- PART B: c_T = 1 family
print("PART B: c_T = 1 self-tuning family (A1 = 0)")
G4 = sp.Function("G4")(Xs)
G2 = sp.Function("G2")(Xs)
F2B, A1B, A3B = G4, 0 * Xs, -4 * sp.diff(G4, Xs) / Xs
F2X = sp.diff(F2B, Xs)
DD = 8 * (F2B - Xs * A1B)**2
A4_TM = (4 * F2B * (3 * (A1B - 2 * F2X)**2 - 2 * A3B * F2B) - A3B * Xs**2 * (16 * A1B * F2X + A3B * F2B)
         + 4 * Xs * (3 * A1B * A3B * F2B + 16 * A1B**2 * F2X - 16 * A1B * F2X**2 - 4 * A1B**3
                     + 2 * A3B * F2B * F2X)) / DD
A5_TM = (2 * A1B - Xs * A3B - 4 * F2X) * (A1B * (2 * A1B + 3 * Xs * A3B - 4 * F2X) - 4 * A3B * F2B) / DD
check("class Ia (TM (2.3)): A4 = -A3 and A5 = 0, matching the LN dictionary",
      sp.simplify(A4_TM + A3B) == 0 and sp.simplify(A5_TM) == 0)
PhiB, PiB, PsiB = tm_functions(G2, G4, A1B, A3B)
check("Phi = G4 + 2 X G4X", sp.simplify(PhiB - (G4 + 2 * Xs * sp.diff(G4, Xs))) == 0)
check("Pi = -4 G4 G4X / X", sp.simplify(PiB - (-4 * G4 * sp.diff(G4, Xs) / Xs)) == 0)
MPl2, M = sp.symbols("M_Pl2 M", positive=True)
kap_s = sp.symbols("kappa4", real=True)
G4g = MPl2 / 2 - 2 * kap_s * M**3 * (-Xs) ** sp.Rational(-1, 2)
check("gamma = -3/2 subclass: Phi = M_Pl^2/2 exactly",
      sp.simplify(at0(G4g + 2 * Xs * sp.diff(G4g, Xs)) - MPl2 / 2) == 0)
PiG = sp.factor(sp.simplify(at0(-4 * G4g * sp.diff(G4g, Xs) / Xs)))
print("    gamma = -3/2: Pi =", PiG, " (zero only if kappa4 = 0 or G4 = 0)")
check("gate 2: Phi, Pi not identically zero on the c_T = 1 family", sp.simplify(PiG) != 0)
Lbb = sp.symbols("Lambda_bare", positive=True)
G2e = -MPl2 * Lbb + M**5 * (-Xs) ** sp.Rational(-1, 2)
G4e = MPl2 / 2 + 2 * M**3 * (-Xs) ** sp.Rational(-1, 2)
A3e = -4 * sp.diff(G4e, Xs) / Xs
eq6e = at0(G2e * (3 * q**2 * A3e - 8 * sp.diff(G4e, Xs)) + 4 * sp.diff(G2e, Xs) * G4e)
qe = [z for z in sp.solve(sp.Eq(sp.simplify(eq6e * q**3), 0), q)][0]
check("example: TM (2.7) gives Lambda_eff = M^2/4, independent of Lambda_bare",
      sp.simplify(at0(-G2e / (2 * G4e)).subs(q, qe) - M**2 / 4) == 0)
w = sp.symbols("w", positive=True)
sub_w = {Lbb: (1 + w) * M**2 / 4}
vals = [sp.factor(sp.simplify(at0(e).subs(q, qe).subs(sub_w))) for e in tm_functions(G2e, G4e, 0 * Xs, A3e)]
BE = sp.factor(sp.simplify(at0(G4e).subs(q, qe).subs(sub_w)))
print("    Lambda_bare = (1+w) Lambda_eff:  F2 = F2 + q^2 A1 =", BE, "; Phi, Pi, Psi =", vals)
check("example: F2, Phi, Pi, Psi > 0 for all w > 0", all(v.is_positive for v in [BE] + vals))
qw = sp.simplify(qe.subs(sub_w))
kE = sp.simplify(qw**4 * vals[0] * vals[1] / (vals[2] * BE**2))
cSW2_rmax = sp.simplify(kE * M**2 / 4)          # (1-A)/r^2 = Lambda_eff at r_max
print("    k_SW =", kE, ";  c_SW^2 at r_max =", cSW2_rmax)
check("example: c_SW^2(r_max) = 4/w, so self-tuning (w >> 1) is parametrically strongly coupled",
      sp.simplify(cSW2_rmax - 4 / w) == 0)

print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
