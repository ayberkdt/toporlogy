# ASM_D2d — finite-strain GTN with nucleation and coalescence (preregistration)

Preregistered 2026-12-03 17:58 +0300 (clock), base `96e0dcb`, branch `claude/asm-1`. Production code:
`FiniteGTNHencky` in `src/toporlogy/core/finite_plasticity.py` gains the optional `nucleation` and `coalescence`
arguments and passes them to the inner `GTN` (ASM_D2c); nothing else changes. Written before this record and only
checked with ruff and mypy. Tests: `tests/toporlogy/test_finite_gtn_nucleation_coalescence.py`, committed with this
record before the first run. Package reference: ASM file 06, D2 (finite strain with volumetric plastic flow;
distinguish f, f*, nucleation, growth, coalescence).

## Reduction (derived here)

The ASM_D2b reduction rests on the GTN increment Δεp = Δε_v 1/3 + Δε_q N being coaxial with εe_tr. Nucleation only
adds a term in ε̄ to the porosity equation R₃, and coalescence only replaces f by f*(f) in Φ; neither changes the flow
direction, so the reduction holds unchanged: the finite update equals the small-strain GTN (same options) driven by
the log strain on coaxial paths, det Fp_{n+1} = det Fp_n exp(Δε_v), and the porosity identity of ASM_D2c holds per
step with ε̄ = p. Sources as ASM_D2c (Chu–Needleman and Tvergaard–Needleman not read).

Synthetic parameters: as ASM_D2b (E = 200 GPa, ν = 0.3, σ₀ = 300 MPa, H = 1 GPa, q = (1.5, 1, 2.25), local_tol =
1e-14), nucleation (f_N, ε_N, s_N) = (0.02, 0.01, 0.005), coalescence (f_c, f_F) = (0.04, 0.3).

## Checks

| ID | Check | Threshold |
|---|---|---|
| DE01 | Inactive options on the ASM_D2b non-proportional path (90 steps), f₀ = 0.02: coalescence (0.5, 0.6) above the path, nucleation centred at ε_N = 10 (s_N = 0.01): P, tangent and state against `FiniteGTNHencky` without options | bitwise equal |
| DE02 | Coaxial path F = diag(exp e), e through (0.02, −0.005, −0.005), (0.04, 0.01, 0), (−0.01, 0, 0.005) (90 steps), f₀ = 0.02, both options: τ against the small-strain GTN σ at ε = diag(e); porosity; ε̄; the path reaches f > f_c and nucleates more than 1e-3 | 1e-10 rel max; 1e-12 abs; 1e-10 rel; holds |
| DE03 | Superposed rotation Q_k F_k (as ASM_D2b DF04), f₀ = 0.02, both options: P(QF) = QP(F); Fp, porosity, p unchanged | 1e-12 rel; 1e-12 abs; 1e-12 rel |
| DE04 | ∂P/∂F against central differences (h = 1e-7) after 59 steps of the non-proportional path, f₀ = 0.02 and 0.05, both options | plastic; 1e-6 rel max\|A\| |
| DE05 | Non-proportional path, f₀ = 0.02, both options, every plastic step: Φ(τ, f*, ε̄) recomputed in the test; det Fp ratio against exp(Δε_v); porosity identity f − f_n − (1 − f)Δε_v − nucleated(p_n, p); Δp ≥ 0 and τ_mΔε_v + qΔε_q ≥ 0 | 1e-12; 1e-12; 1e-12; 0 violations |
| DE06 | Regression: `test_gtn.py`, `test_finite_gtn.py`, `test_gtn_nucleation_coalescence.py` as at `96e0dcb` (31 passed, 3 strict xfails) | all pass |

Run: `python -m pytest tests/toporlogy/test_finite_gtn_nucleation_coalescence.py tests/toporlogy/test_gtn.py
tests/toporlogy/test_finite_gtn.py tests/toporlogy/test_gtn_nucleation_coalescence.py -q -s -rfEX -p no:randomly
-p no:cacheprovider`, log `docs/olcumler/asm_d2d_ilk_kosu.txt`.

Not claimed: anything beyond ASM_D2c and ASM_D2b (same model forms, same first-order porosity–det Fp gap, same local
solve limits), FE use with nucleation or coalescence, localisation, failure, experimental validity.
