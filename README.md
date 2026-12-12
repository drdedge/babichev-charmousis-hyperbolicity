# The near-horizon gradient instability of the Babichev–Charmousis black hole is a loss of hyperbolicity in every slicing

**Author:** David S. Edgeley, Independent Researcher (ORCID [0009-0005-9120-0802](https://orcid.org/0009-0005-9120-0802))

## Summary

Even-parity perturbations of the Babichev–Charmousis (BC) black hole have a negative squared angular
propagation speed near the horizon. The BC black hole is a Schwarzschild–de Sitter solution with a linearly
time-dependent scalar, found in a self-tuning scalar–tensor model. The negative speed was found in Lemaître
coordinates, and it has been left open whether it survives a change of slicing. This note shows that it does,
at the level of the principal symbol:

1. **An elementary lemma (Theorem 1).** Take two modes with positive kinetic and radial coefficients, coupled at
   principal order through a symmetric angular block W with W₂₂ > 0, and at least two angular variables. Their
   principal polynomial is hyperbolic with respect to some covector if and only if det W ≥ 0, apart from one
   decoupled exception.
2. **Application to BC (Theorem 2).** The principal symbol of the linearised field equations is derived
   covariantly and its gauge structure is checked. The gauge-invariant characteristic polynomial is hyperbolic
   with respect to no covector exactly on an interval 0 < r < r*, given in closed form, that contains the horizon.
3. **Consequence (Proposition 3).** In every slicing, frozen-coefficient modes that are not pure gauge grow at a
   rate unbounded in the wave number.

The decoupled form of this mechanism is due to Reall, Tanahashi and Way (arXiv:1406.3379).

## Files

| File | Content |
|---|---|
| `src/paper_F11.pdf` | The paper (8 pages). |
| `src/paper_F11.tex`, `src/references.bib` | LaTeX source (class `revtex4-2`) and bibliography. Compile with `pdflatex paper_F11; bibtex paper_F11; pdflatex paper_F11; pdflatex paper_F11`. |
| `scripts/F09_hairy_ds_vacuum_stability.py` | The stability window −2 < u < 2/3, u ≠ 0, on the de Sitter vacuum. |
| `scripts/F10_gates_even_parity.py` | Inputs from Takahashi–Motohashi (TM), the comparison with their printed formulas, and the c_T = 1 example. |
| `scripts/F11_hyperbolicity_lemma.py` | Theorem 1: witness polynomial, sector edges, crossing covector, Laguerre identity; numerical witness lines. |
| `scripts/F12_bc_covariant_symbol.py` | BC as Horndeski, field-equation checks, the covariant principal symbol and its factorisation, comparison with TM. |
| `scripts/F13_bc_symbol_gauge_region.py` | Gauge independence of Q₂Q₄, the exact non-hyperbolic region, Theorem 2 on covariant quantities, mutation tests. Runs F12 in-process. |
| `scripts/*.log` | Output of each script. |

The scripts' docstrings mention working notes and earlier scripts of the research programme (for example
`X1`, `P5`, `R2`, `R3`, `F-01`, `F08`) that are not part of this archive. Each script's checks are
self-contained; those references record provenance only.

The Lean library is the companion software record
[doi:10.5281/zenodo.25128119](https://doi.org/10.5281/zenodo.25128119)
(GitHub `drdedge/pseudo-riemannian-lean`, release `v0.5.0-research.0926c31`). The two Lean theorems used here are
in `PseudoRiemannian/Matter/Horndeski/LaguerreQuartic.lean` there.

## Evidence levels

- **L**: Lean 4, kernel-checked; standard axioms only.
- **S**: exact symbolic (SymPy).
- **N**: numerical, 40 significant digits (mpmath).
- **P**: proof on paper, not formalised.
- **C**: cited.

## Claim → evidence

| # | Claim (paper location) | Level | Evidence |
|---|---|---|---|
| 1 | Gårding's cone Γ is convex and P is hyperbolic w.r.t. each of its points (Sec. II) | C | Gårding 1959, Thm 2, p. 961; p. 958 for the Lorentz-signature and product facts used in Theorem 1 case (b) |
| 2 | Γ is the connected component of {P ≠ 0} containing ξ₀ (Sec. II) | P | Short proof in the paper (open and closed in {P ≠ 0}; continuity of roots) |
| 3 | Theorem 1, "if": case (a) via K^{-1/2}NK^{-1/2} ⪰ 0; case (b) as a product of two quadratic forms | S + P | F11 S8 (case a); S9 (factorisation for case b) |
| 4 | Theorem 1: reduction to (a, b, 0) by rotation and convexity; needs n ≥ 2 | P | Paper |
| 5 | Sectors T, R, M; uniformity within a sector | P | Paper |
| 6 | Witness polynomial f(t) = det(tS − W), Eq. (4) | S | F11 S1, S2 |
| 7 | Sectors T, R: product of roots det W/(S₁S₂) < 0 | S | F11 S3 |
| 8 | Sector M: edge arguments with t* | S | F11 S4 |
| 9 | Crossing covector, Eq. (5): U, V > 0, U/V ∈ (c₂², c₁²] | S | F11 S5 |
| 10 | Eq. (6): p(0) = −W₁₂², p′(0) = 0, p″(0) = 2α₁α₂; signs α₁ < 0 < α₂ | S + P | F11 S6 (signs: P) |
| 11 | Laguerre identity, Eq. (7), and the obstruction | **L** | `laguerre_rootedQuartic_eq`, `not_rootedQuartic_of_neg_local_max` in `LaguerreQuartic.lean` of the software record; both in its `Test/Audit.lean` (standard axioms only). F11 S7 also checks the identity symbolically |
| 12 | Witness lines in the ordered sector at sample points r < r_max and r_max < r < r* | N | F11 N12 |
| 13 | BC as Horndeski with G₄ = ζ + βX, K = 2ηX − 2Λ; scalar equation E_φ (Sec. III B) | S | F12 part 1 |
| 14 | Field-equation checks: background, wrong-Λ negative control, off-shell (4 components), FLRW, gauge kernel, Bianchi, symmetry | S | F12 part 1. The Kobayashi–Yamaguchi–Yokoyama App. B terms were transcribed from a secondary summary; their correctness rests on these checks, not on the citation |
| 15 | Six mutation tests; the Bianchi-preserving one is caught only by the background, off-shell and FLRW checks | S | F13 PART D |
| 16 | Factorisation det 𝒫₇ = C ω̂⁸ Q₂ Q₄ (Eq. 8), with C = −Λ_eff u² ζ⁷ (u−2)⁵/(512 q²) ≠ 0 for monic Q₂, Q₄ | S | F12 part 3; F13 PART A (generic k̂_φ). C is the ω̂¹⁴ coefficient of the product of the odd and even block determinants printed in `F12_bc_covariant_symbol.log` (k̂_φ = 0), extracted with SymPy |
| 17 | ω̂⁸ is gauge; the complements h_ρa = 0, h_θa = 0 give the same Q₂Q₄ with the same constant | P + S | Argument in the paper (P); F13 PART A (S, at two exact background points) |
| 18 | Rank 7 of the 11 × 11 symbol at a generic real covector | S | F13 PART A |
| 19 | Rank 6 on Q₄ = 0, including complex ω̂ | N | F13 PART A |
| 20 | Q₄ in the form (9) with coefficients (10); det W, Eq. (11) | S | F12 parts 3, 5; F13 PART C |
| 21 | de Sitter limit: w₁₂ = 0, w₁ = c_SW² | S | F12 part 3 |
| 22 | Window −2 < u < 2/3, u ≠ 0: positivity of the tensor and scalar coefficients on the de Sitter vacuum | S | F09. Identification with the window of Babichev et al. (arXiv:1803.11444, eqs. 65–68): P |
| 23 | Theorem 2: discriminant, leading coefficient, N(1/3), N(1) = 4u², σ* in closed form, σ* ∈ (1/3, 1), σ* → 1/3 at the window edges | S | F13 PART B; F12 part 5 |
| 24 | Theorem 2: logical chain (i)–(vi) | P | Paper |
| 25 | Facts (a)–(c) after Theorem 2: σ ≥ 1 ⇒ det W < 0; c_SW² − c_GW² and the sector split; zero not pole; static-region criterion | S + P | F13 PART C |
| 26 | u = −1: σ* = (8 + 3√5)/19, r*³ = 57μ/(Λ_eff(5 + 9√5)); r* = 0.3494, r_max = 0.3044 | S + N | F12 part 5; agrees with F10 |
| 27 | Comparison with TM: Q₄ equals the quartic from TM (4.22), (4.23), (4.27), as printed in arXiv:2106.07128 v1/v2, in all variables | S | F12 part 4; TM's matrices coded in F10 (`symbol_matrices`) |
| 28 | TM (4.29), as printed in arXiv v1/v2, matches only when the first-bracket A′ is read as dA/dr; otherwise it differs by √(1 − A) | S | F12 part 4 (all four readings tested). TM is cited from arXiv v2 |
| 29 | Proposition 3 (frozen-coefficient non-gauge growth in every slicing) | P (+ S for Eq. 8) | det 𝒫₇ = 0 at a complex root with ω̂ ≠ 0 gives a kernel vector with h_τa = 0, non-gauge by uniqueness; the Bianchi identity gives the remaining equations. The numerical rank 6 (row 19) is a remark only |
| 30 | Lax–Mizohata: conditional ill-posedness | C | Lax 1957, §2, Thm 2.1 and p. 635; Lerner–Nguyen–Texier §1.1 for Mizohata's removal of the simplicity assumption. Mizohata 1961 itself was not consulted; the paper says so |
| 31 | Remark (c_T = 1, conditional): TM's reduced symbol for the example f₂ = s₄ = −X^{−3/2}, f₄ = 4X^{−5/2} of Babichev et al. satisfies the hypotheses for r ≤ r_max and every ϖ > 0; c_SW²(r_max) = 4/ϖ | S + C | F11 S11; F10 PART B. Family from arXiv:1712.04398, eqs. (18)–(21), (25)–(27). Not a statement about the physical characteristic polynomial |
| 32 | The scalar's own principal part vanishes on SdS: (ηg − βG)ξξ = −β(G + Λ_eff g)ξξ = 0; hence never weakly coupled in the sense of Reall and Kovács–Reall | P | One line from E_φ, η = −βΛ_eff and G_μν = −Λ_eff g_μν |
| 33 | c_GW² ≠ 1; c_SW² ≫ 1 near a small hole | S | From Eq. (10) with σ(r_h) = 1/(Λ_eff r_h²) |
| 34 | Window ↔ the inequalities of Babichev et al.: β < 0: Λ/(3ζ) < Λ_eff < Λ/ζ ⇔ −2 < u < 0; β > 0: Λ/ζ < Λ_eff < 3Λ/ζ ⇔ 0 < u < 2/3 | P + C | Algebra; arXiv:1803.11444, eqs. 65–68 |
| 35 | Fig. 1: σ*(u), σ = 1 and the c_SW = c_GW curve | S | Drawn by pgfplots from the closed forms of rows 23 and 25 |
| 36 | Theorem 1 scope: diagonal K, G is no loss (simultaneous congruence); W₂₂ > 0 is a hypothesis | P | Paper, after Theorem 1 |

## What the paper claims as new

1. The coupled two-mode lemma (Theorem 1), presented as elementary.
2. Its application to BC with the covariantly derived, gauge-checked symbol (Theorem 2).
3. The closure of TM's slicing caveat, at linear order and principal order (Proposition 3).
4. The link to the mechanism of Reall, Tanahashi and Way.

It states explicitly that "no common time ⇒ no hyperbolic slicing" is not new.

## Reproduce

The scripts need Python 3 with SymPy (tested with 1.14) and mpmath. From `scripts/`:

```
python F09_hairy_ds_vacuum_stability.py
python F10_gates_even_parity.py
python F11_hyperbolicity_lemma.py
python F12_bc_covariant_symbol.py
python F13_bc_symbol_gauge_region.py
```

Each prints its checks and a summary; compare with the `.log` files. F13 runs F12 in-process and needs it in the
same folder. For the Lean theorems, see the reproduction section of the software record.

## Use of AI systems

See the AI-use statement in the Acknowledgments of the paper.

## Licence

The paper, its LaTeX source, the scripts and the logs in this repository are released under the Creative Commons
Attribution 4.0 International licence (CC BY 4.0); see `LICENSE`.
