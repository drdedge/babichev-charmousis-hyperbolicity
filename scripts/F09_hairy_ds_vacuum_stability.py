"""F09 gate, spine check: cosmological stability of the hairy de Sitter vacuum of the BC model.

Model (Babichev-Charmousis 1312.3204): zeta R - eta (d phi)^2 + beta G^{mu nu} d phi d phi - 2 Lambda.
At mu = 0 the BC solution is flat-sliced de Sitter with phi = q tau (tau = Lemaitre time), so the
k = 0 FLRW perturbation theory applies with phi_dot = q, phi_ddot = 0, H constant.

Inputs and their evidence level:
 * Energy constraint E(X, H) on k = 0 FLRW, X := phi_dot^2/2 (KYY convention, lapse N = 1):
   assembled from the k = 0 forms of the Programme F Hamiltonians (F-01; the reductions are Lean-verified in
   FabFourFLRW.lean, but this script does not run Lean: it re-derives E from the reduced Lagrangian below):
     H_J = 3 V_J phi_dot^2 (3H^2) with V_J = beta;  H_G = -6 V_G H^2 with V_G = zeta;
     kinetic eta phi_dot^2 = 2 eta X;  vacuum energy 2 Lambda.
 * Scalar current (shift symmetry) J = (1/a^3) dL/d phi_dot, from the reduced k = 0 Lagrangians
   (lapse N; up to total derivatives; G^{tt} = 3H^2 on k = 0):
     L_G = -6 zeta a a_dot^2 (George, V_G const), L_J = 3 beta a a_dot^2 phi_dot^2 (John, k = 0),
     L_kin = eta a^3 phi_dot^2, L_Lambda = -2 Lambda a^3.
   (Cross-check: the lapse derivative of these reproduces E; done below.)
 * Sigma = X dE/dX + (1/2) H dE/dH,  Theta = -(1/6) dE/dH, and
   G_T = 2(G4 - 2 X G4X), F_T = 2 G4 (here G4 = zeta + beta X),
   G_S = Sigma G_T^2/Theta^2 + 3 G_T,  F_S = (1/a) d/dt(a G_T^2/Theta) - F_T
   are quoted from Kobayashi-Yamaguchi-Yokoyama 1105.5723 (level C; to be compared with the verbatim
   transcription in raw/X1_formula_extraction.md).  G_T, F_T are independently S-verified in F-03.
Checks:
 (1) lapse derivative of the reduced Lagrangian reproduces E (so E is the F-01 constraint, not a recollection);
 (2) the background equations give H^2 = -eta/(3 beta) and X = q^2/2 with q^2 = (zeta eta + beta Lambda)/(beta eta),
     i.e. exactly the mu = 0 limit of the BC solution verified in F08_bc_selftuned_sds.py;
 (3) with u := beta q^2/zeta:  G_T = zeta(2 - u), F_T = zeta(2 + u), G_S = 12 zeta u^2 (2 - u)/(2 - 3u)^2,
     F_S = 4 zeta u^2/(2 - 3u), c_s^2 = (2 - 3u)/(3(2 - u));
 (4) for zeta > 0 the four conditions G_T, F_T, G_S, F_S > 0 hold iff -2 < u < 2/3 and u != 0,
     which is the BCEL window (1712.04398 / 1803.11444, as quoted by P5 and translated in F08 section 4).
Run: python -I F09_hairy_ds_vacuum_stability.py
"""
import site
import sys

sys.path.append(site.getusersitepackages())

import sympy as sp

t = sp.symbols("t")
zeta, eta, beta, Lam, q = sp.symbols("zeta eta beta Lambda q", real=True)
N = sp.symbols("N", positive=True)
H, X, u = sp.symbols("H X u", real=True)
a = sp.Function("a")(t)
phi = sp.Function("phi")(t)
ok = True

# reduced k = 0 Lagrangians with lapse N (F-01 forms; a_dot -> a_dot/N, phi_dot -> phi_dot/N, measure N a^3)
ad, pd = sp.diff(a, t), sp.diff(phi, t)
L = (-6 * zeta * a * ad**2 / N                      # George, V_G = zeta constant
     + 3 * beta * a * ad**2 * pd**2 / N**3          # John on k = 0 (V_J = beta)
     + eta * a**3 * pd**2 / N                       # -eta (d phi)^2
     - 2 * Lam * a**3 * N)                          # -2 Lambda
# (1) energy constraint E := -(1/a^3) dL/dN at N = 1, in terms of H, X
E_from_L = sp.simplify(-sp.diff(L, N).subs(N, 1) / a**3)
E_from_L = sp.simplify(E_from_L.subs(ad, H * a).subs(pd, sp.sqrt(2 * X)))
E = 2 * eta * X + 2 * Lam - 6 * zeta * H**2 + 18 * beta * H**2 * X   # F-01 Hamiltonians
print("(1) E from reduced Lagrangian:", sp.expand(E_from_L))
ok &= sp.simplify(E_from_L - E) == 0

# scalar current J = (1/a^3) dL/d phi_dot at N = 1
J = sp.simplify((sp.diff(L, pd).subs(N, 1) / a**3).subs(ad, H * a))
print("    J =", sp.factor(J))

# (2) background: J = 0 with phi_dot = q != 0, and E = 0
Hroots = sp.solve(sp.Eq(sp.simplify(J.subs(pd, q) / q), 0), H)
Hsq = sp.simplify(Hroots[0]**2)
Xsol = sp.solve(sp.Eq(E.subs(H**2, Hsq), 0), X)[0]
q2_BC = (zeta * eta + beta * Lam) / (beta * eta)
print("(2) H^2 =", Hsq, "  X =", sp.simplify(Xsol), "  q^2/2 (BC) =", sp.simplify(q2_BC / 2))
ok &= sp.simplify(Hsq + eta / (3 * beta)) == 0
ok &= sp.simplify(Xsol - q2_BC / 2) == 0

# (3) KYY coefficients
G4 = zeta + beta * X
G4X = sp.diff(G4, X)
GT = 2 * (G4 - 2 * X * G4X)
FT = 2 * G4
Sigma = X * sp.diff(E, X) + H * sp.diff(E, H) / 2
Theta = -sp.diff(E, H) / 6
GS = Sigma * GT**2 / Theta**2 + 3 * GT
FS = H * GT**2 / Theta - FT          # (1/a) d/dt(a GT^2/Theta) with GT, Theta constant on de Sitter

# on the background: eta = -3 beta H^2, X = q^2/2, q^2 = u zeta / beta
bg = {eta: -3 * beta * H**2}
sub = lambda e: sp.simplify(e.subs(bg).subs(X, u * zeta / (2 * beta)))
res = {"G_T": sub(GT), "F_T": sub(FT), "G_S": sub(GS), "F_S": sub(FS)}
expect = {"G_T": zeta * (2 - u), "F_T": zeta * (2 + u),
          "G_S": 12 * zeta * u**2 * (2 - u) / (2 - 3 * u)**2, "F_S": 4 * zeta * u**2 / (2 - 3 * u)}
for k in res:
    good = sp.simplify(res[k] - expect[k]) == 0
    print(f"(3) {k} = {sp.factor(res[k])}   matches expected: {good}")
    ok &= good
cs2 = sp.simplify(res["F_S"] / res["G_S"])
print("    c_s^2 =", sp.factor(cs2))
ok &= sp.simplify(cs2 - (2 - 3 * u) / (3 * (2 - u))) == 0
print("    Theta on background =", sp.factor(sub(Theta)), " (vanishes at u = 2/3: F_S changes sign through a pole)")

# (4) the window, with zeta > 0
zp = sp.symbols("zp", positive=True)
conds = [sp.simplify(res[k].subs(zeta, zp) / zp) > 0 for k in res]
win = sp.reduce_inequalities(conds, u)
print("(4) stability set (zeta > 0):", win)
bcel = sp.Union(sp.Interval.open(-2, 0), sp.Interval.open(0, sp.Rational(2, 3)))
win_set = win.as_set() if hasattr(win, "as_set") else win
print("    BCEL window (-2, 0) U (0, 2/3):", bcel, " equal:", win_set == bcel)
ok &= win_set == bcel

print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
