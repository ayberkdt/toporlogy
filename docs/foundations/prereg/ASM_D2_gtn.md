# ASM_D2 — GTN porous plasticity at a material point, growth only (preregistration)

Preregistered 2026-12-03 16:43 +0300 (clock), base `b773c64`, branch `claude/asm-1`. Production code
`src/toporlogy/core/porous_plasticity.py` (`GTN`, `porosity_limit`) was written before this record; it was only
imported and checked with ruff and mypy (no numerical evaluation). Tests: `tests/toporlogy/test_gtn.py`, written with
this record and committed with it before the first run. Package reference: ASM file 06, D2 text and gates D11–D12.

## Sources and conventions

Source status: the yield function is the form written in the package (file 06):
Φ = (q/σ_flow)² + 2q₁f* cosh(3q₂σ_m/(2σ_flow)) − (1 + q₃f*²), σ_m = tr σ/3 tension-positive. **Gurson (1977),
Tvergaard and Needleman, Aravas and Lemaitre (R07) were not read in this session**; no agreement with them is claimed.
The package asks to "start with no nucleation or coalescence and prove f → 0 gives J2": this slice does exactly that
(f* = f, growth only). Everything else is derived here (module docstring): associated flow split into Δε_v and Δε_q
with the normality condition Δε_v Φ_q − Δε_q Φ_m = 0; growth ḟ = (1 − f) tr ε̇_p from matrix incompressibility, backward
Euler 1 − f = (1 − f_n)/(1 + Δε_v); matrix equivalent strain from (1 − f)σ_f Δε̄ = σ:Δε_p; σ_f = σ₀ + Hε̄; a 4 × 4
Newton system with analytic Jacobian, backtracking and bounds; the algorithmic tangent from the implicit function
theorem. The q₁, q₂, q₃ below are synthetic test values, not taken from a source.

Independent references used by the tests:

- f = 0: the existing `Hill48` with von Mises coefficients (F = G = H = ½, L = M = N = 3/2) and the same linear
  hardening (ASM C2, a separate return mapping in Mandel form).
- Hydrostatic loading, H = 0: Φ = 0 with q = 0 gives σ_m = S(f) = (2σ₀/(3q₂)) acosh((1 + q₃f²)/(2q₁f)); with
  K(ε̇_v − ε̇_v^p) = S'(f) ḟ and ḟ = (1 − f) ε̇_v^p, df/dε_v = (1 − f)K/(K + S'(f)(1 − f)), integrated by `solve_ivp`
  (DOP853, rtol 1e-13). Backward Euler is first order in the step.
- Pure shear (σ_m = 0, f constant by symmetry): q = c σ_f, c = √(1 − 2q₁f + q₃f²), Δε̄ = k Δε_q, k = c/(1 − f). On a
  monotone path with fixed N the plastic strain is path independent: ε_q = (√3Gγ − cσ₀)/(3G + cHk), q = √3Gγ − 3Gε_q,
  exact for any step size.

## Synthetic parameters

E = 200 GPa, ν = 0.3 (K = 166.67 GPa, G = 76.92 GPa), σ₀ = 300 MPa, H = 1 GPa (0 in DG02), q₁ = 1.5, q₂ = 1, q₃ = 2.25
(f_lim = 1/q₁). The tests use `local_tol = 1e-14` (the default is 1e-12): the identities below are residuals of the
local system, and 1e-14 keeps their per-step values well under the thresholds whatever the step size.

## Checks

| ID | Check | Threshold |
|---|---|---|
| DG01 | f₀ = 0 against Hill48 (von Mises, H) on a non-proportional path (uniaxial strain, added shear, reversal with xz shear; 120 steps): stress, plastic strain, ε̄ vs p, tangent; f stays 0 and Δε_v = 0 | stress 1e-10 rel max\|σ\|; ε_p 1e-10 rel; ε̄ 1e-10 rel; tangent 1e-8 rel; f, Δε_v exactly 0 |
| DG02 | Hydrostatic, f₀ = 0.01, H = 0: one step from the virgin state to (1 ∓ 1e-9) of the onset ε_v = S(f₀)/K is elastic / plastic, the plastic one with σ_m = S(f₀); then ε_v from onset to onset + 0.02 in N = 200, 400, 800 steps: f against the ODE, observed orders of the error in f − f₀; σ_m = S(f) and dev σ = 0 at every step | onset exact flags, 1e-8 rel; orders in [0.8, 1.2]; error at N = 800 ≤ 1e-2 of f_ref − f₀; S(f) 1e-10 rel; dev σ 1e-12 σ₀ |
| DG03 | Pure shear γ = 0 → 1e-2 (50 steps), f₀ = 0.05, H = 1 GPa: elastic just below γ_y = cσ₀/(√3G); q, σ_xy and ε̄ against the closed form at every step; σ_m = 0, f = f₀ | 1e-10 rel; \|σ_m\| ≤ 1e-10 σ₀; \|f − f₀\| ≤ 1e-14 |
| DG04 | Mixed path (high-triaxiality tension, added shear, partial unloading, compression with shear; 120 steps), f₀ = 0.02: at every plastic step \|Φ\| (recomputed in the test from σ, f, ε̄); normality: the component of Δε_p normal to ∂Φ/∂σ (test-side gradient) over max\|Δε_p\|; mass identity (1 − f)(1 + tr Δε_p) − (1 − f_n); work identity ((1 − f)σ_fΔε̄ − σ:Δε_p)/σ₀; Δε̄ ≥ 0 and σ:Δε_p ≥ 0; elastic steps leave the state unchanged (bitwise); 0 ≤ f < f_lim | 1e-12; 1e-9; 1e-12; 1e-12; 0 violations; exact; holds |
| DG05 | Algorithmic tangent against central differences of the Voigt stress (engineering shear, h = 1e-7) at plastic states after triaxial + shear (f₀ = 0.01, 0.05), at a hydrostatic plastic state (f₀ = 0.01), and at an elastic state (tangent = ℂ_e bitwise) | 1e-6 rel max\|ℂ\| |
| DG06 | Committed state not modified by `update`; `porosity_limit` (1.5, 0) = 1/3, (1.5, 2.25) = 1/1.5, (1, 2) = 1, (1, 1) = 1; H = 0: dissipation = plastic work > 0; H > 0: energy and dissipation None; committed porosity −1e-3, 0.67, 0.9 → ValueError; constructor refusals q₁ = 0, q₂ < 0, q₃ < 0, f₀ < 0, f₀ = 0.7 ≥ f_lim, H < 0, K = 0 | exact |

D12 (triaxiality dependence against independent data) is **NOT VALIDATED**: no data set was read. D11's "rollback"
is DG06's unmodified committed state together with the `ReturnMappingFailure` on non-convergence (not provoked here).

Run: `python -m pytest tests/toporlogy/test_gtn.py -q -s -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_d2_ilk_kosu.txt`.

Not claimed: nucleation, coalescence, f* ≠ f, finite strain, FE use (the model follows the small-strain history
contract but no FE problem is run here), localisation regularisation, a structural failure claim, Lemaitre damage,
agreement with any published GTN implementation, or experimental validity.

## Result

**Run 1** (2026-12-03 16:44, HEAD `b8fe765`, log `docs/olcumler/asm_d2_ilk_kosu.txt`): **9 passed**, no change to
code, tests or thresholds.

| ID | Measured |
|---|---|
| DG01 | 120 steps, 94 plastic. Against Hill48 (von Mises): stress 1.7e-13, plastic strain 1.9e-13, ε̄ vs p 7.9e-14, tangent 1.5e-13; f and Δε_v exactly 0 |
| DG02 | Onset Σ_m,y = 839.941 MPa (ε_v = 5.0396e-3): elastic below, plastic above, \|σ_m − Σ_y\|/Σ_y 1.3e-10. ODE f(ε_v,y + 0.02) = 0.03091678. Error in f − f₀: 5.49e-5, 2.75e-5, 1.37e-5 (N = 200, 400, 800), orders 1.000, 1.000. σ_m − S(f) 1.9e-16; dev σ 4.0e-16 σ₀ |
| DG03 | γ_y = 2.0828e-3 (q_y/σ₀ = 0.925), elastic just below. q 4.3e-16, σ_xy 3.2e-16, ε̄ 9.1e-15 against the closed form; σ_m = 0 and f = f₀ exactly |
| DG04 | 120 steps, 91 plastic: \|Φ\| ≤ 1.3e-15; normality 1.5e-15; mass identity 1.1e-16; work identity 5.8e-18; no negative Δε̄ or plastic work; elastic steps unchanged; f between 0.01367 (compression) and 0.02942 (f₀ = 0.02) |
| DG05 | \|ℂ − ℂ_fd\|/max\|ℂ\| = 1.3e-9 (f₀ = 0.01 and 0.05 after triaxial + shear), 6.0e-9 (hydrostatic, which checks the infinitesimal-shear ratio r), 3.7e-14 (elastic, ℂ = ℂ_e bitwise). The plastic tangent is non-symmetric by 6e-6 to 2e-5 of max\|ℂ\| |
| DG06 | Committed state unchanged; f_lim values as stated; H = 0 dissipation = plastic work = 5.26e6 J/m³ > 0; H > 0 energy and dissipation None; all refusals raise |

Scope: material point, small strain, growth only, matrix with linear hardening. D11 is met for f → 0, hydrostatic and
shear responses and porosity bounds; D12 (triaxiality against data) is NOT VALIDATED. Nucleation, coalescence, finite
strain, FE use and regularisation remain open.

**Code change after run 1** (ASM_D2b): the GTN local solve was changed in `07a600b`, `5f0cd45` and `dca12a2`. The
primary solve is again the 4 × 4 Newton, now with an absorbing f = 0 below 1e-20 and exact zero volumetric and
porosity increments there; a reduced solve (Δε_v eliminated, ln f re-solved from the consistency residual) is a
fallback used only when the primary fails. `test_gtn.py` was re-run with each change; at `8dff169`
(`docs/olcumler/asm_d2b_kosu4.txt`) all nine checks pass with the run 1 numbers above. In ASM_D2b run 3, DG01 failed
on a 1e-26 roundoff volumetric increment at an absorbing point (the threshold is exactly 0), which `dca12a2` fixed.
