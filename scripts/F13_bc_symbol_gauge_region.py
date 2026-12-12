"""F13: follow-ups to the fable referee R3 (raw/R3_fable_F11_review.md) on the BC covariant symbol (F12).

Runs F12_bc_covariant_symbol.py in-process (its own 40 checks must pass) and reuses its objects.

PART A  Gauge independence of Q2 Q4 (R3 issue 4).
        - For omega != 0, the t_{tau a} = 0 complement gives det M7 = const * omega^8 * Q2 Q4 (F12).
        - Here the complements t_{rho a} = 0 and t_{theta a} = 0 are added, at a generic covector
          (omega, k_rho, k_theta, k_phi). They give k_rho^8 Q2 Q4 and k_theta^8 Q2 Q4, with the same constant.
        - The full 11x11 symbol has rank 7 at a generic covector (4 gauge directions) and rank 6 on Q4 = 0.
          This holds also at complex omega, where the kernel has one non-gauge direction.
        - Exact at two rational background points; the singular values at the complex roots are N (40 digits).
PART B  Exact non-hyperbolic region on BC (R3 issue 6), in sigma = (1 - A)/(Lambda_eff r^2).
        Shows that the non-hyperbolic set is {sigma > sigma*(u)}, a single interval r < r*, which extends
        inside the horizon. Exact checks:
        - closed forms of sigma* and r*;
        - the discriminant factorisation;
        - N(1/3) < 0 on the window;
        - sigma* < 1;
        - sigma* -> 1/3 at both window edges;
        - agreement with R2's y* (N).
PART C  Theorem 2 on the covariant quantities only (R3 issue 8). All exact in sigma.
        - The normalised quantities c_SW^2, c_GW^2, w1, w2 and w12^2 as products of window-signed factors.
        - The hypotheses of Theorem 1.
        - Which sector step (M1 or M3) the near-horizon region uses.
PART D  Mutation tests of the field equations (R3 issue 5).
        - Six deliberate errors in the field equations are each caught by F12 parts 1-2.
        - The Bianchi-preserving rescaling is caught only by the background, off-shell and FLRW checks.
Evidence: S throughout, except where marked N.
"""
import site
import sys
import io
import contextlib
import time

sys.path.append(site.getusersitepackages())
import sympy as sp
import mpmath as mp

HERE = __file__.rsplit("\\", 1)[0] if "\\" in __file__ else __file__.rsplit("/", 1)[0]
SRC = open(HERE + "/F12_bc_covariant_symbol.py", encoding="utf-8").read()
T0 = time.time()
ok = True


def check(name, cond):
    global ok
    cond = bool(cond)
    ok = ok and cond
    print(("  PASS " if cond else "  FAIL ") + name, flush=True)


def run(src, upto=None):
    if upto is not None:
        src = src[:src.index(upto)]
    ns = {"__name__": "f12", "__file__": HERE + "/F12_bc_covariant_symbol.py"}
    buf = io.StringIO()
    err = None
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, "F12", "exec"), ns)
    except SystemExit:
        pass
    except Exception as ex:          # a mutation can break a later step; record it as a failure
        err = repr(ex)
    return ns, buf.getvalue(), err


print("F12 re-run in-process", flush=True)
ns, out, err = run(SRC)
npass, nfail = out.count("  PASS "), out.count("  FAIL ")
print("  F12: %d PASS, %d FAIL, exception: %s  (%.0fs)" % (npass, nfail, err, time.time() - T0))
check("F12 runs clean (40 PASS, 0 FAIL)", npass == 40 and nfail == 0 and err is None)

symbol, etaM, tM, tsym, psih = ns["symbol"], ns["etaM"], ns["tM"], ns["tsym"], ns["psih"]
p1_fr, p2_fr, Rm_fr, cpl_bc = ns["p1_fr"], ns["p2_fr"], ns["Rm_fr"], ns["cpl_bc"]
w, kr, kt = ns["w"], ns["kr"], ns["kt"]
Q2n, Q4n = ns["Q2n"], ns["Q4n"]
u, Le, r, s, q, zeta = ns["u"], ns["Le"], ns["r"], ns["s"], ns["q"], ns["zeta"]
w1c, w2c, w12c, cSW2, cGW2, detWn = ns["w1c"], ns["w2c"], ns["w12c"], ns["cSW2"], ns["cGW2"], ns["detWn"]
zero = ns["zero"]

# ================================================================= PART A
print("PART A: gauge independence of Q2 Q4; rank of the full 11x11 symbol", flush=True)
kp = sp.Symbol("k_phi", real=True)
for numsub in ({u: -1, Le: sp.Rational(1, 2), r: sp.Rational(1, 5), s: sp.Rational(7, 10), q: 1, zeta: 1},
               {u: sp.Rational(1, 2), Le: sp.Rational(1, 3), r: sp.Rational(3, 2), s: sp.Rational(9, 10), q: 2, zeta: 3}):
    N_ = lambda e: sp.sympify(e).subs(numsub)
    sigv = numsub[s]**2 / (numsub[Le] * numsub[r]**2)
    print("  background point u = %s, sigma = %s" % (numsub[u], sigv))
    p1n = [N_(v) for v in p1_fr]
    p2n = p2_fr.applyfunc(N_)
    Rmn = [[[[N_(Rm_fr[a][b][c][d]) for d in range(4)] for c in range(4)] for b in range(4)] for a in range(4)]
    cpl = tuple(N_(c) for c in cpl_bc)
    dE, dEp = symbol(etaM, etaM, p1n, p2n, Rmn, [w, kr, kt, kp], tM, psih, cpl)
    Q2g = N_(Q2n).subs(kt**2, kt**2 + kp**2)
    Q4g = sp.expand(N_(Q4n).subs(kt, sp.sqrt(kt**2 + kp**2)))
    check("    Q4 depends on (k_theta, k_phi) only through k_theta^2 + k_phi^2 (polynomial after substitution)",
          sp.Poly(Q4g, w, kr, kt, kp) is not None and not Q4g.has(sp.sqrt(kt**2 + kp**2)))
    phys = sp.expand(Q2g * Q4g)

    def reduced(drop):
        keep = [(a, b) for a in range(4) for b in range(a, 4) if drop not in (a, b)]
        unk = [tsym[k_] for k_ in keep] + [psih]
        sub0 = {tsym[(min(drop, b), max(drop, b))]: 0 for b in range(4)}
        rows = [sp.expand(dE[a, b].subs(sub0)) for (a, b) in keep] + [sp.expand(dEp.subs(sub0))]
        return sp.Matrix(7, 7, lambda i, j: sp.diff(rows[i], unk[j]))

    consts = []
    for drop, kname in ((0, w), (1, kr), (2, kt)):
        ratio = sp.cancel(sp.factor(reduced(drop).det()) / (kname**8 * phys))
        consts.append(ratio)
        print("    gauge t_{%d a} = 0: det M7 / (xi_%d^8 Q2 Q4) = %s" % (drop, drop, ratio))
    check("    the three complements t_{tau a}, t_{rho a}, t_{theta a} = 0 give xi_a^8 Q2 Q4 with one common constant",
          all(c_.free_symbols == set() and c_ != 0 for c_ in consts) and consts[0] == consts[1] == consts[2])
    allk = [(a, b) for a in range(4) for b in range(a, 4)]
    unk = [tsym[k_] for k_ in allk] + [psih]
    rows = [dE[a, b] for (a, b) in allk] + [dEp]
    M11 = sp.Matrix(11, 11, lambda i, j: sp.diff(rows[i], unk[j]))
    gen = {w: sp.Rational(3, 7), kr: sp.Rational(5, 11), kt: sp.Rational(2, 3), kp: sp.Rational(1, 13)}
    check("    full 11x11 symbol has rank 7 at a generic real covector (kernel = 4 gauge directions)",
          M11.subs(gen).rank() == 7)
    # real spatial covector; with k_rho = 0 the omega^2-roots of Q4 are c_theta,+-^2 |k_perp|^2, one negative here
    kk = {kr: 0, kt: sp.Rational(2, 3), kp: sp.Rational(1, 13)}
    roots = sp.Poly(Q4g.subs(kk), w).nroots(n=40)
    ncomplex = sum(1 for z in roots if abs(sp.im(z)) > 1e-20)
    print("    omega-roots of Q4 at k = (0, 2/3, 1/13):", [sp.N(z, 8) for z in roots])
    mp.mp.dps = 40
    rank6 = True
    for z in roots:
        Mz = M11.subs(kk).subs(w, z).evalf(40)
        Mm = mp.matrix(11, 11)
        for i_ in range(11):
            for j_ in range(11):
                Mm[i_, j_] = mp.mpc(str(sp.re(Mz[i_, j_])), str(sp.im(Mz[i_, j_])))
        sv = sorted([abs(complex(x_)) for x_ in mp.svd_c(Mm, compute_uv=False)])
        print("      omega = %s: 6 smallest singular values %s" % (sp.N(z, 6), ["%.1e" % v for v in sv[:6]]))
        rank6 = rank6 and sv[4] < 1e-30 and sv[5] > 1e-6
    check("    N: on Q4 = 0 the 11x11 symbol has rank 6 (5 = 4 gauge + 1 physical), including at %d complex omega"
          % ncomplex, rank6 and ncomplex >= 2)
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ================================================================= PART B
print("PART B: exact non-hyperbolic region in sigma = (1 - A)/(Lambda_eff r^2)", flush=True)
sig = sp.Symbol("sigma", positive=True)
Nq = (3 * u**2 - 8 * u + 8) * sig**2 + 8 * (u - 1) * sig + u**2
to_sig = lambda e: sp.factor(sp.simplify(sp.sympify(e).subs(s, sp.sqrt(sig * Le) * r)))
check("det What/(K11 K22) = -N(sigma) / (4 sigma (2 - u)^2)  (so det What < 0 <=> N(sigma) > 0)",
      zero(to_sig(detWn) + Nq / (4 * sig * (2 - u)**2)))
disc = sp.factor(sp.discriminant(Nq, sig))
print("  discriminant of N in sigma:", disc)
check("discriminant = 4 (2 - 3u)(2 + u)(2 - u)^2  (real roots exactly for -2 <= u <= 2/3)",
      zero(disc - 4 * (2 - 3 * u) * (2 + u) * (2 - u)**2))
check("N(1/3) = 4 (3u - 2)(u + 2)/9  (< 0 on the window: the smaller root is < 1/3, outside every patch)",
      zero(Nq.subs(sig, sp.Rational(1, 3)) - 4 * (3 * u - 2) * (u + 2) / 9))
sig_star = (4 * (1 - u) + (2 - u) * sp.sqrt((2 - 3 * u) * (2 + u))) / (3 * u**2 - 8 * u + 8)
check("sigma* = [4(1-u) + (2-u) sqrt((2-3u)(2+u))]/(3u^2 - 8u + 8) is the larger root",
      zero(sp.expand(Nq.subs(sig, sig_star))))
check("sigma* < 1 on the window: N(1) = 4u^2 > 0 and vertex 4(1-u)/(3u^2-8u+8) < 1 (3u^2 - 4u + 4 > 0)",
      zero(Nq.subs(sig, 1) - 4 * u**2) and sp.discriminant(3 * u**2 - 4 * u + 4, u) < 0)
check("sigma* -> 1/3 at both window edges u = -2, 2/3",
      sp.simplify(sig_star.subs(u, -2)) == sp.Rational(1, 3) and sp.simplify(sig_star.subs(u, sp.Rational(2, 3))) == sp.Rational(1, 3))
print("  mu > 0 <=> sigma > 1/3 (sigma = mu/(Lambda_eff r^3) + 1/3, decreasing in r); leading coefficient of N > 0")
print("  => det What < 0 <=> sigma > sigma*  <=>  r < r* = [mu/(Lambda_eff (sigma* - 1/3))]^(1/3), for every r > 0")
ystar = (-1 + sp.sqrt(9 + 36 * u**2 / ((2 - 3 * u) * (2 + u)))) / 4
devs = [abs(sp.N(1 / (3 * sig_star - 1) - ystar, 30).subs(u, uv)) for uv in
        (sp.Rational(-19, 10), -1, sp.Rational(-1, 3), sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(13, 20))]
check("N: R2's y* = (r*/r_max)^3 / 2 equals 1/(3 sigma* - 1) (6 values of u, 30 digits)", max(devs) < 1e-25)
# exact: y* is the positive root of 2y^2 + y - 1 = 9u^2/(2D), D = (2-3u)(2+u); with y = 1/t, t = 3 sigma - 1 > 0
# this reads 2D(2 + t - t^2) - 9u^2 t^2 = 0, which must be a multiple of N(sigma).
tt = 3 * sig - 1
Dd = (2 - 3 * u) * (2 + u)
Ey = sp.expand(2 * Dd * (2 + tt - tt**2) - 9 * u**2 * tt**2)
check("R2's y* = 1/(3 sigma* - 1) exactly: 2D(2 + t - t^2) - 9u^2 t^2 (t = 3 sigma - 1) is a multiple of N(sigma); "
      "both are the positive root", sp.rem(sp.Poly(Ey, sig), sp.Poly(Nq, sig)).is_zero)
print("  r* lies in the static region iff sigma* > sigma(r_c) = 1/(Lambda_eff r_c^2) [A(r_c) = 0]  (P)")
for uv in (sp.Rational(-19, 10), -1, sp.Rational(-1, 2), sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(13, 20)):
    print("    u = %s: sigma* = %s" % (uv, sp.N(sig_star.subs(u, uv), 12)))
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ================================================================= PART C
print("PART C: Theorem 2 from the covariant normalised quantities (no TM input)", flush=True)
c_sw, c_gw, W1, W2, W12sq = [to_sig(e) for e in (cSW2, cGW2, w1c, w2c, w12c)]
print("  c_SW^2 =", c_sw, "; c_GW^2 =", c_gw)
print("  w1 =", W1, "; w2 =", W2, "; w12^2 =", W12sq)
check("c_SW^2 = (2 - 3u) sigma/(2 - u) > 0 and c_GW^2 = (2 + u)/(2 - u) > 0 on the window",
      zero(c_sw - (2 - 3 * u) * sig / (2 - u)) and zero(c_gw - (2 + u) / (2 - u)))
check("w2 = c_GW^2 > 0  (Theorem 1 needs W22 > 0)", zero(W2 - (2 + u) / (2 - u)))
check("w1 = (2 - 3u)(1 - sigma)/(2(2 - u))  (< 0 exactly where dA/dr > 0, i.e. sigma > 1)",
      zero(W1 - (2 - 3 * u) * (1 - sig) / (2 * (2 - u))))
check("w12^2 = u^2 (3 sigma - 1)^2/(4 sigma (2 - u)^2)  (> 0 iff mu > 0, since 3 sigma - 1 = 3 mu/(Lambda_eff r^3))",
      zero(W12sq - u**2 * (3 * sig - 1)**2 / (4 * sig * (2 - u)**2)))
check("normalised symbol: P/(K1 K2) = (x - c_SW^2 y - w1 z)(x - c_GW^2 y - w2 z) - w12^2 z^2 with det = -N/(4 sigma (2-u)^2)",
      zero(sp.expand(W1 * W2 - W12sq + Nq / (4 * sig * (2 - u)**2))))
check("sector order: c_SW^2 - c_GW^2 = [(2 - 3u) sigma - (2 + u)]/(2 - u)",
      zero(c_sw - c_gw - ((2 - 3 * u) * sig - (2 + u)) / (2 - u)))
print("  u < 0: (2 - 3u) sigma > 2 + u for all sigma >= 1, so the near-horizon region is the ordered case (M3)")
print("  u > 0: M3 for sigma > (2 + u)/(2 - 3u), M1 for 1 <= sigma < (2 + u)/(2 - 3u)")
check("(2 + u)/(2 - 3u) < 1 for u < 0 and > 1 for 0 < u < 2/3",
      zero((2 + u) / (2 - 3 * u) - 1 - 4 * u / (2 - 3 * u)))
print("  (%.0fs)" % (time.time() - T0), flush=True)

# ================================================================= PART D
print("PART D: mutation tests of the field equations (F12 parts 1-2 re-run per mutation)", flush=True)
muts = {
    "M1 Riemann term x2": [("+ G4X * sum(Rm[m][a][nn][b] * pu[a] * pu[b]", "+ 2 * G4X * sum(Rm[m][a][nn][b] * pu[a] * pu[b]")],
    "M2 sign of box phi_mn": [("- G4X * box * p2[m, nn]", "+ G4X * box * p2[m, nn]")],
    "M3 (box^2 - p2sq)/2 -> /4": [("G4X * (box**2 - p2sq) / 2", "G4X * (box**2 - p2sq) / 4")],
    "M4 E_phi beta -> 2 beta": [("Ephi = eta * box - beta * sum(", "Ephi = eta * box - 2 * beta * sum(")],
    "M5 whole curvature x phi phi combination x2 (Bianchi-preserving)": [
        ("G4, G4X, K, KX = zeta + beta * XK, beta, 2 * eta * XK - 2 * Lam, 2 * eta",
         "G4, G4X, K, KX = zeta + 2 * beta * XK, beta, 2 * eta * XK - 2 * Lam, 2 * eta"),
        ("- G4X * Rs * p1[m] * p1[nn] / 2", "- 2 * G4X * Rs * p1[m] * p1[nn] / 2"),
        ("+ G4X * sum(Ric[l, m] * pu[l] for l in rng) * p1[nn]", "+ 2 * G4X * sum(Ric[l, m] * pu[l] for l in rng) * p1[nn]"),
        ("+ G4X * sum(Ric[l, nn] * pu[l] for l in rng) * p1[m]", "+ 2 * G4X * sum(Ric[l, nn] * pu[l] for l in rng) * p1[m]"),
        ("- g[m, nn] * G4X * RicPP", "- 2 * g[m, nn] * G4X * RicPP"),
        ("+ G4X * sum(Rm[m][a][nn][b] * pu[a] * pu[b]", "+ 2 * G4X * sum(Rm[m][a][nn][b] * pu[a] * pu[b]")],
    "M6 phi_lm phi^l_n coefficient x2": [("+ G4X * sum(p2[l, m] * p2m[l, nn] for l in rng)",
                                         "+ 2 * G4X * sum(p2[l, m] * p2m[l, nn] for l in rng)")],
}
caught = {}
for name, reps in muts.items():
    src = SRC
    for a_, b_ in reps:
        assert src.count(a_) == 1, (name, a_, src.count(a_))
        src = src.replace(a_, b_)
    t0 = time.time()
    _, o_, e_ = run(src, upto="# ================================================================= PART 3")
    fails = [ln.strip()[5:70] for ln in o_.splitlines() if ln.startswith("  FAIL")]
    if e_ is not None:
        fails.append("EXCEPTION " + e_[:60])
    caught[name] = fails
    print("  %s: %d checks fail (%.0fs)" % (name, len(fails), time.time() - t0), flush=True)
    for f_ in fails:
        print("        ", f_)
check("every mutation is caught by at least one F12 part-1/2 check", all(len(v) > 0 for v in caught.values()))
m5 = caught["M5 whole curvature x phi phi combination x2 (Bianchi-preserving)"]
check("M5 (Bianchi-preserving) is not caught by the generic-point checks (i)-(iii); only by part 1",
      len(m5) > 0 and not any(f_.startswith(("(i)", "(ii)", "(iii)")) for f_ in m5))

print("total time %.0fs" % (time.time() - T0))
print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
