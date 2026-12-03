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

## Result

Four runs of `test_finite_gtn.py` (runs 2–4 together with `test_gtn.py`, since the GTN local solve changed), thresholds
unchanged throughout.

**Run 1** (16:52, HEAD `5f7f970`, log `docs/olcumler/asm_d2b_ilk_kosu.txt`): 5 passed, 4 failed. DF01, DF04 and DF06
raised `ReturnMappingFailure` on the non-proportional path: an implementation defect of the GTN local solve (ASM_D2
code), which left the admissible set at f = 0 (a roundoff Δε_v made f negative) and under about −8 GPa mean stress
(Δε_v < −f_n). DF07 is test design: the reference `brentq` used rtol = 4e-16, below scipy's minimum 4 eps, and raised
before any comparison (strict xfail; post hoc DF07b with rtol 1e-15 committed in `e9c5343` before its first run).
Fix `07a600b`: the growth law solved for Δε_v = (f − f_n)/(1 − f), Newton on (Δε_q, ε̄) with ln f re-solved from the
consistency residual by a bracketed safeguarded Newton, porosity below 1e-20 flushed to an absorbing f = 0.

**Run 2** (17:04, HEAD `e9c5343`, log `docs/olcumler/asm_d2b_kosu2.txt`): 13 passed, 1 xfailed, 5 failed. The reduced
solve alone failed near hydrostatic and coaxial states (DF02, DF03, DF04, DF07b and DG05 at f₀ = 0.05). Fix `5f0cd45`:
the original 4 × 4 Newton (with the absorbing f = 0) is the primary solve; the reduced solve is a fallback used only
when the primary raises; the tangent always comes from the primary Jacobian.

**Run 3** (17:07, HEAD `5f0cd45`, log `docs/olcumler/asm_d2b_kosu3.txt`): 15 passed, 1 xfailed, 3 failed. DF01 and
DG01 failed on a 1e-26 to 1e-27 roundoff porosity and volumetric increment from the absorbing rows (thresholds
"exactly 0"); fix `dca12a2` sets the volumetric and porosity Newton components exactly to 0 at absorbing points.
DF07b is test design: the fixed bracket end 0.95 for the lateral stretch asks the reference material point for a 5 %
lateral strain jump from the committed state, where the GTN local solve does not converge (the failure is in the
reference, not in the FE). Strict xfail; post hoc DF07c brackets around the previous lateral stretch
([λ_prev − 0.005, λ_prev + 1e-9], each axial step being 0.002 in log strain), committed in `8dff169` before its first
run.

**Run 4** (17:08, HEAD `8dff169`, log `docs/olcumler/asm_d2b_kosu4.txt`): **18 passed, 2 xfailed** (DF07, DF07b).

| ID | Measured (run 4) |
|---|---|
| DF01 | 90 steps, 90 plastic, against `FiniteJ2Hencky`: P 1.1e-13, Fp 3.6e-15, p 5.8e-15, tangent 2.7e-14; f exactly 0; \|det Fp − 1\| ≤ 5.1e-15 |
| DF02 | Kirchhoff stress against the small-strain GTN in log strain 1.9e-13; porosity 1.2e-13; det Fp against Π exp(Δε_v) 3.8e-15; f at the end 0.106703. Recorded: (1 − f₀)/(1 − f) − det Fp = −6.14e-5 (backward Euler growth against the exponential map) |
| DF03 | 90 steps, 88 plastic: τ against σ 7.8e-14; porosity 3.2e-15; ε̄ 1.4e-14; f between 0.018167 and 0.092044 |
| DF04 | Rotation up to 2.7 rad: P(QF) − QP(F) 6.7e-14; Fp and porosity 1.8e-15; p 9.5e-15 |
| DF05 | \|A − A_fd\|/max\|A\| = 9.0e-10 (f₀ = 0.02, f 0.0356), 9.6e-10 (f₀ = 0.05, f 0.0651), 2.9e-9 (elastic) |
| DF06 | \|Φ(τ)\| ≤ 5.1e-15; det Fp ratio against exp(Δε_v) 1.6e-15; no negative Δε̄ or plastic work; committed state unchanged; refusals raise; det Fp at the end 0.980118 (plastic compaction) |
| DF07 | strict xfail (test design, run 1) |
| DF07b | strict xfail (test design, run 3) |
| DF07c | FE bar (H8 2 × 1 × 1, rollers), 25 steps to ln λ = 0.05: τ₁₁ and \|S_other\| against the stress-controlled material point 2.6e-11 σ₀; lateral stretch 8.2e-14; porosity 1.2e-14 (f at the end 0.021130, τ₁₁ 335.259 MPa) |
| DF08 | `test_finite_plasticity.py`, `test_finite_perzyna.py`, `test_fea_finite_history.py` at `8dff169`: 29 passed, 1 xfailed (the existing ASM_FEA strict xfail), log `docs/olcumler/asm_d2b_regresyon.txt` |

`test_gtn.py` in run 4 reproduces the ASM_D2 run 1 numbers with the changed local solve (DG01 1.7e-13, DG02 orders
1.000 and 1.000, DG03 4.3e-16, DG04 ≤ 1.5e-15, DG05 ≤ 6.0e-9, DG06 as before); the ASM_D2 Result notes this.

Scope: finite-strain GTN material point with growth only, isotropic Hencky elasticity, exponential map with plastic
volume change, and one homogeneous FE check. The porosity–det Fp identity holds to first order only (DF02 recorded).
The DF07b failure shows that the GTN local solve does not converge for a 5 % strain increment from some states: large
increments need substepping or a more robust solve (open). Nucleation, coalescence, plastic spin, localisation and
failure in FE, rate and temperature remain open.
