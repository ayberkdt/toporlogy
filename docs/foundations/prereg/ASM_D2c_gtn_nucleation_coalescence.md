# ASM_D2c — GTN with strain-controlled nucleation and coalescence at a material point (preregistration)

Preregistered 2026-12-03 17:28 +0300 (clock), base `cd1dc4b`, branch `claude/asm-1`. Production code: optional
`nucleation = (f_N, ε_N, s_N)` and `coalescence = (f_c, f_F)` of `GTN` in `src/toporlogy/core/porous_plasticity.py`
(new methods `effective_porosity`, `nucleated`; attributes `f_lim_star`, `kappa`; the default, both None, is the
growth-only D2 model). The code was written before this record and only imported and checked with ruff and mypy.
Tests: `tests/toporlogy/test_gtn_nucleation_coalescence.py`, committed with this record before the first run. Package
reference: ASM file 06, D2: "Distinguish porosity f, effective f*, nucleation and growth, coalescence, plastic volume
change"; gate D11.

## Model (derived here; module notes of `porous_plasticity`)

Source status: the nucleation and coalescence forms are the ones usually attributed to Chu and Needleman (1980) and
Tvergaard and Needleman (1984); **neither text was read in this session**, and no agreement with them is claimed.
They are model choices here:

- Nucleation, strain controlled: ḟ = (1 − f) tr ε̇_p + A(ε̄) ε̄̇, A(ε̄) = f_N/(s_N √(2π)) exp(−½((ε̄ − ε_N)/s_N)²).
  The step integrates the nucleation part exactly in ε̄: R₃ = f − f_n − (1 − f)Δε_v − (f_N/2)(erf(u) − erf(u_n)),
  u = (ε̄ − ε_N)/(s_N √2); ∂R₃/∂ε̄ = −A(ε̄). With nucleation f = 0 is not absorbing.
- Coalescence: Φ uses f* = f for f ≤ f_c and f* = f_c + κ(f − f_c) above, κ = (f_lim* − f_c)/(f_F − f_c), f_lim* the
  collapse porosity of Φ in f* (1/q₁ = 2/3 for the q values here); the surface collapses at f = f_F, so the admissible
  porosity is [0, f_F) and `f_lim` = f_F. ∂Φ/∂f picks up κ; the kink at f_c is not smoothed.
- With nucleation, a failure of the primary 4 × 4 solve is raised (the reduced fallback eliminates the growth law
  without the nucleation term); with coalescence alone the fallback is unchanged. Tangent formula unchanged.

Synthetic parameters (not from a source): as ASM_D2 (E = 200 GPa, ν = 0.3, σ₀ = 300 MPa, H = 1 GPa or 0, q = (1.5, 1,
2.25)), local_tol = 1e-14; nucleation (f_N, ε_N, s_N) = (0.04, 0.004, 0.002) unless stated; coalescence (f_c, f_F) =
(0.03, 0.2), κ = 3.7451.

Independent references used by the tests:

- Pure shear (σ_m = 0 by symmetry, so Δε_v = 0 and f = f₀ + nucleated(0, ε̄)): Φ = 0 gives q = c(f)σ_f,
  c = √(1 − 2q₁f + q₃f²), and the work equation gives dε_q/dε̄ = (1 − f)/c, so ε_q(ε̄) = ∫₀^ε̄ (1 − f(s))/c(f(s)) ds
  (`scipy.integrate.quad`). The step's end-point values make the discrete ε_q a right Riemann sum of this integral:
  first order, exact when f is constant (ASM_D2 DG03).
- Hydrostatic, H = 0: σ_m = S(f*) = (2σ₀/(3q₂)) acosh((1 + q₃f*²)/(2q₁f*)), and
  df/dε_v = (1 − f)K/(K + S'(f*) κ (1 − f)) by `solve_ivp` (DOP853, rtol 1e-13), split at f = f_c by an event.

## Checks

| ID | Check | Threshold |
|---|---|---|
| DN01 | Inactive extensions on the DG04 mixed path (f₀ = 0.02, 120 steps): coalescence with f_c = 0.5 above the path, and nucleation centred far beyond it (ε_N = 10, s_N = 0.01): stress, tangent and state against the growth-only model; `f_lim` = f_F = 0.6 | bitwise equal |
| DN02 | Pure shear γ = 0 → 0.03, nucleation (0.04, 0.006, 0.003), f₀ = 0.01 and f₀ = 0 (nucleation from zero), N = 100, 200, 400 steps: σ_m = 0; f − f₀ − nucleated(0, ε̄) at every step; \|Φ\| at plastic steps; final ε_q against the quadrature at the final ε̄, observed orders; f grows by more than 0.01 | \|σ_m\| ≤ 1e-10 σ₀; 1e-14; 1e-12; orders in [0.8, 1.2], error at N = 400 ≤ 1e-2 rel |
| DN03 | Hydrostatic, H = 0, f₀ = 0.04 > f_c (whole path on the coalescence branch): onset at S(f*(f₀))/K, one step at (1 ∓ 1e-9) elastic / plastic; ε_v from onset to onset + 0.02 in N = 200, 400, 800: f against the ODE, observed orders of the error in f − f₀; σ_m = S(f*(f)) and dev σ = 0 at every step | exact flags, 1e-8 rel; orders in [0.8, 1.2]; error at N = 800 ≤ 1e-2; 1e-10 rel; 1e-12 σ₀ |
| DN03b | Hydrostatic, H = 0, f₀ = 0.02 crossing f_c (ε_v from onset to onset + 0.03, N = 400): σ_m = S(f*(f)) and dev σ = 0 at every step; f at the end above f_c and against the ODE split at f_c (no order claimed: the kink inside a step gives an O(h) error that depends on where f_c falls) | 1e-10 rel; 1e-12 σ₀; error ≤ 1e-2 of f_ref − f₀ |
| DN04 | DG04 mixed path (120 steps), f₀ = 0.02, nucleation and coalescence: \|Φ(σ, f*, ε̄)\| (test side); normality against ∂Φ/∂σ with f*; mass identity f − f_n − (1 − f) tr Δε_p − nucleated(ε̄_n, ε̄); work identity; Δε̄ ≥ 0 and σ:Δε_p ≥ 0; elastic steps unchanged (bitwise); 0 ≤ f < f_F; at least one state above f_c | 1e-12; 1e-9; 1e-12; 1e-12; 0 violations; exact; holds; holds |
| DN05 | Tangent against central differences (h = 1e-7) after the DG05 triaxial + shear path with nucleation (0.04, 0.003, 0.002), f₀ = 0.01; with coalescence, f₀ = 0.04 (state above f_c); with nucleation (0.02, 0.003, 0.002) from f₀ = 0; hydrostatic with coalescence, f₀ = 0.04 | plastic; 1e-6 rel max\|ℂ\|; coalescence cases f > f_c |
| DN06 | f₀ = 0 with nucleation on the DG01 non-proportional path (120 steps): f = 0 exactly up to the first plastic step and > 0 after it; f ≥ 0; Φ, normality, mass and work identities as DN04; no sign violations; elastic steps unchanged | as DN04 |
| DN07 | f*(0, 0.01, f_c, 0.1, f_F) = (0, 0.01, f_c, f_c + 0.07κ, f_lim*); `f_lim` = f_F; nucleated(−1 → ε_N) = nucleated(ε_N → 1) = f_N/2; committed state not modified by `update`; committed porosity f_F or 0.3 → ValueError; constructor refusals f_N = 0, s_N = 0, ε_N = NaN, f_c = 0, f_c = 0.7 ≥ f_lim*, f_F = f_c, f_F = 1.2, f₀ = f_F | first three exact, others 1e-15; exact |
| DN08 | Regression: `test_gtn.py` and `test_finite_gtn.py` as at `cd1dc4b` (18 passed, 2 strict xfails) | all pass |

Run: `python -m pytest tests/toporlogy/test_gtn_nucleation_coalescence.py tests/toporlogy/test_gtn.py
tests/toporlogy/test_finite_gtn.py -q -s -rfEX -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_d2c_ilk_kosu.txt`.

Not claimed: agreement with Chu–Needleman, Tvergaard–Needleman or any published GTN implementation; parameter values
for any material; stress-controlled nucleation; a smoothed f*; finite-strain nucleation or coalescence
(`FiniteGTNHencky` stays growth only); behaviour at f → f_F (the collapse itself is not tested); robustness of the
local solve for large increments; localisation regularisation, FE use or a structural failure claim; D12
(triaxiality against data) stays NOT VALIDATED.
