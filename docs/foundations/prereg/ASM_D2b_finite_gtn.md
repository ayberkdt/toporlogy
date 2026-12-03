# ASM_D2b — finite-strain GTN by the Hencky exponential map (preregistration)

Preregistered 2026-12-03 16:52 +0300 (clock), base `aab6d10`, branch `claude/asm-1`. Production code: `FiniteGTNHencky`
and an `extra_state` pass-through in the shared `_HenckyExponentialMap` of `src/toporlogy/core/finite_plasticity.py`
(the base passes further state fields of the small-strain model, here the porosity, in and out; the F1 and F2 models
have none, so their path is unchanged). The code was written before this record and only imported and checked with
ruff and mypy. Tests: `tests/toporlogy/test_finite_gtn.py`, committed with this record before the first run.
Package reference: ASM file 06, D2: "Finite strain version requires compatible multiplicative kinematics and volumetric
plastic flow (cannot enforce det Fp = 1 with void growth)".

## Model and reduction (derived here)

F = Fe Fp, Hencky elasticity (Kirchhoff τ = K tr εe 1 + 2G dev εe, εe = ½ ln be), Φ of ASM_D2 evaluated with τ in
place of σ, exponential update Fp_{n+1} = Fe_tr⁻¹ exp(Δεp) F. The return of the small-strain `GTN` (ASM_D2,
VERIFIED_SCOPE) gives Δεp = Δε_v 1/3 + Δε_q N with N = (3/2) dev τ_tr/q_tr, coaxial with εe_tr by isotropy; Δεp then
commutes with be_tr, so εe_{n+1} = εe_tr − Δεp exactly and the finite update is the small-strain one in
(½ ln be_tr, τ), as for F1 (module notes of `finite_plasticity`). Since tr Δεp = Δε_v ≠ 0,
det Fp_{n+1} = det Fp_n exp(Δε_v): plastic volume change, consistent with void growth. The porosity keeps the backward
Euler growth of GTN, 1 − f = (1 − f_n)/(1 + Δε_v), which matches the matrix-incompressibility identity
det Fp = (1 − f₀)/(1 − f) only to first order in the step; the difference is recorded (DF02), not thresholded.
Sources: as ASM_D2 (Gurson, Tvergaard–Needleman and finite-strain GTN texts not read).

Parameters as ASM_D2: E = 200 GPa, ν = 0.3, σ₀ = 300 MPa, H = 1 GPa (0 in DF02), q = (1.5, 1, 2.25); tests use
local_tol = 1e-14.

## Checks

| ID | Check | Threshold |
|---|---|---|
| DF01 | f₀ = 0 against `FiniteJ2Hencky` (same K, G, σ₀, H) on a non-proportional path (stretch, simple shear, rotation with stretch; 90 steps): P, Fp, p, tangent ∂P/∂F; f = 0, det Fp = 1 | P 1e-10 rel; Fp 1e-10; p 1e-10 rel; tangent 1e-8 rel; f exactly 0; \|det Fp − 1\| ≤ 1e-12 |
| DF02 | F = λI, ln J from 0 to ε_v,y + 0.1 (100 steps), f₀ = 0.01, H = 0: Kirchhoff stress against the small-strain GTN driven by ε = (ln J/3) 1; porosity; det Fp against Π exp(Δε_v); (1 − f₀)/(1 − f) − det Fp recorded | 1e-12 rel; 1e-12 rel; 1e-12 rel |
| DF03 | Coaxial path F = diag(exp e), e through (0.03, −0.01, −0.01), (0.06, 0.02, 0), (−0.02, 0, 0.01) (90 steps), f₀ = 0.02: τ against small-strain GTN σ at ε = diag(e); porosity; ε̄ | 1e-10 rel max; 1e-12 abs; 1e-10 rel |
| DF04 | Superposed rotation Q_k F_k (Q_k about a fixed axis, angle 0.03k) on the DF01 path, f₀ = 0.02: P(QF) = Q P(F); Fp, porosity, p unchanged | 1e-12 rel; 1e-12 abs; 1e-12 rel |
| DF05 | ∂P/∂F against central differences (h = 1e-7) after 59 steps of the DF01 path (f₀ = 0.02, 0.05; plastic) and at an elastic state | 1e-6 rel max\|A\| |
| DF06 | On the DF01 path, f₀ = 0.02, every plastic step: Φ(τ, f, ε̄) recomputed in the test; det Fp_{n+1}/det Fp_n = exp(Δε_v); Δε̄ ≥ 0 and σ_mΔε_v + qΔε_q ≥ 0; committed state not modified; refusals: det F ≤ 0 → InadmissibleState, committed porosity 0.9 → ValueError, q₁ = 0 → ValueError | 1e-12; 1e-12; 0 violations; exact |
| DF07 | FE (`HistoryProblem`, Total Lagrangian, H8 box 2 × 1 × 1 m, rollers on x = y = z = 0, end x = 2 m prescribed), f₀ = 0.02, ln λ = 0 → 0.05 in 25 steps (tol 1e-11): τ₁₁ = λ²S₁₁ and \|S_other\| against a stress-controlled material point (lateral stretch from brentq on τ₂₂ = 0 with the same model); lateral stretch; porosity at every Gauss point | 1e-8 σ₀; 1e-10 rel; 1e-10 abs |
| DF08 | Regression of the shared base: `test_finite_plasticity.py`, `test_finite_perzyna.py`, `test_fea_finite_history.py` pass as before (fast and their strict xfails unchanged) | all pass |

Run: `python -m pytest tests/toporlogy/test_finite_gtn.py -q -s -p no:randomly -p no:cacheprovider` (log
`docs/olcumler/asm_d2b_ilk_kosu.txt`) and the DF08 files (log `docs/olcumler/asm_d2b_regresyon.txt`).

Not claimed: nucleation, coalescence, a growth law consistent with det Fp beyond first order, plastic spin, finite
strain anisotropy, localisation or failure in FE (DF07 is homogeneous), temperature or rate, experimental validity.
