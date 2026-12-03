# ASM_F2 (rate part) — finite Perzyna viscoplasticity, Hencky elasticity, exponential map (preregistration)

Preregistered 2026-12-03 12:40 +0300 (clock), base `add8087` (the FE-A result commit), branch `claude/asm-1`. Production code
written before this record and only imported and checked with ruff and mypy: `src/toporlogy/core/finite_plasticity.py`
(shared base `_HenckyExponentialMap`; `FiniteJ2Hencky` unchanged in behaviour; new `FinitePerzynaHencky` delegating to
the small-strain `Perzyna`; the time step is passed through). Tests: `tests/toporlogy/test_finite_perzyna.py`, written
after this record. Package reference: ASM file 04, F2 ("Perzyna-type finite viscoplastic flow Δγ = Δt/τ0
⟨f_{n+1}/σref⟩^m"), check F13 (rate sweep and Δt convergence) and the F01–F10 subset that applies to the rate law.
F14 (temperature sweep, adiabatic balance) and thermal expansion: **not in this slice** (no sourced temperature cards).

## Derivation

The exponential-map reduction of ASM_F1 uses only that the small-strain return is radial (deviatoric plastic
increment coaxial with the trial deviator at fixed pressure). Perzyna's backward-Euler return has that form, so
εe_{n+1} = εe_tr − Δεp in the log strain and the finite update is the small-strain Perzyna return in (½ ln be_tr, τ).
Closed form used by P02/P03 (uniaxial Kirchhoff stress, m = 1, linear hardening, constant log-strain rate ė, derived
here): η = τ0 σ_ref, T = η/(E + H), t_y = σ_y/(E ė), s = t − t_y ≥ 0:
f(s) = E ė T (1 − e^(−s/T)), p(s) = (E ė/(E + H)) (s − T(1 − e^(−s/T))), τ11 = E(ė t − p); backward Euler of this
linear system is first order in Δt.

## Parameters

E = 200 GPa, ν = 0.3, σ_y = 250 MPa, H = 1 GPa, σ_ref = 100 MPa. P02: m = 1, T = 10 s (τ0 = 2.01e4 s),
ė = 2.5e-5 s⁻¹ to ln λ = 0.02 (t_y = 50 s, end 800 s). Hand values: steady overstress E ė T = 50 MPa;
p(800 s) = 0.018408, τ11(800 s) = 318.4 MPa.

## Checks

| ID | Check | Threshold |
|---|---|---|
| P01 | Rate-independent limit as an asymptotic regime: random non-proportional path (30 steps, Δt = 1 s), d(τ0) = max over steps ‖P_Perzyna − P_F1‖/‖P_F1‖; m = 1, τ0 ∈ {1, 1e-2, 1e-4, 1e-6} s: slopes log10(d(τ0)/d(τ0/100))/2; m = 3, τ0 ∈ {1e-2, 1e-5, 1e-8} s: slopes log10(d/d')/3 (derived order 1/m) | m = 1: ∈ [0.95, 1.05]; m = 3: ∈ [0.30, 0.37] |
| P02 | Δt convergence against the closed form: uniaxial stress (lateral stretch by Newton on P22 = 0, \|τ22\| ≤ 1e-10 σ_y), first step to t_y, then N equal steps, N ∈ {100, 200, 400, 800}: e(N) = max over steps \|τ11 − closed form\|/σ_y; ratios e(N)/e(2N) | ∈ [1.6, 2.4] |
| P03 | Rate sweep ė ∈ {2.5e-7, 2.5e-6, 2.5e-5, 2.5e-4} s⁻¹ (N = 400): τ11 at ln λ = 0.02 strictly increasing with ė; each within the closed form | 1e-3 σ_y |
| P04 | Δt = 0 probe from a plastic state: no flow, state bitwise unchanged, stress = elastic trial (= FiniteJ2Hencky with σ_y = 1e12 from the same Fp) | bitwise; 1e-12 rel |
| P05 | Full residual (independent: scipy logm/expm, Mandel stress) at every step of random paths, m ∈ {1, 3}, τ0 = 10 s: ‖Fp_{n+1} − expm(Δp N) Fp_n‖/‖Fp_n‖; rate equation \|Δp − (Δt/τ0)(f_{n+1}/σ_ref)^m\|/Δp at flowing steps; det Fp − 1 | 1e-10; 1e-9; 1e-10 |
| P06 | Superposed rotation Q_k on the P05 path: P(QF) = Q P(F), Fp and p unchanged | 1e-11 rel |
| P07 | dP/dF vs central FD (as ASM_F1 F07) at flowing states m = 1, m = 3 and an elastic (unloaded) state | 1e-6 rel |
| P08 | Dissipation increment ≥ 0 at every step of P02 (N = 100) and P05 | ≥ 0 |
| P09 | FE: `HistoryProblem` homogeneous uniaxial bar (box 2 × 1 × 1 H8, rollers, TimeStep Δt) on the P02 path (N = 100): τ11 = λ²S11 at every point vs the material-point path with the same steps | 1e-8 σ_y |
| P10 | Regression after the refactor: `test_finite_plasticity.py` (11 passed) and `test_fea_finite_history.py` (10 passed, 1 strict xfail) unchanged | as stated |

Run: `python -m pytest tests/toporlogy/test_finite_perzyna.py -q -s -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_f2_ilk_kosu.txt`; P10 log `docs/olcumler/asm_f2_p10_kosu.txt`. Not claimed: temperature
dependence, thermal expansion, adiabatic heating (F14), creep–plasticity coupling, calibration to any material,
m < 1 behaviour near f = 0 beyond what the small-strain Perzyna record covers.

## Result (written after the run, 2026-12-03)

Preregistration commit `b7da634`. Before that commit the P09 solver tolerance in the test was set to 1e-11 (the value
FE-A A03 used; the record does not fix it).

**Run 1** (`docs/olcumler/asm_f2_ilk_kosu.txt`): 8 passed. No change after the run, no threshold changed. P10
(`docs/olcumler/asm_f2_p10_kosu.txt`): `test_finite_plasticity.py` and `test_fea_finite_history.py` 21 passed, 1
xfailed (the A03 strict xfail), as stated.

| ID | Measured (run 1) | Threshold |
|---|---|---|
| P01 | m = 1: d = 2.78e-3, 2.78e-5, 2.78e-7, 2.78e-9, slopes 1.000, 1.000, 1.000; m = 3: d = 9.72e-3, 9.72e-4, 9.72e-5, slopes 0.333, 0.333 | [0.95, 1.05]; [0.30, 0.37] |
| P02 | e(N) = 2.06e-2, 1.19e-2, 6.36e-3, 3.30e-3; ratios 1.72, 1.88, 1.92; N = 800 end τ11 = 318.408 MPa (hand 318.4), p = 0.018408 (hand 0.018408) | [1.6, 2.4] |
| P03 | τ11(0.02) = 269.15, 273.63, 318.41, 765.87 MPa (strictly increasing); worst end vs closed form 7.9e-5 σ_y | increasing; 1e-3 |
| P04 | state bitwise unchanged; stress vs elastic trial 0 | bitwise; 1e-12 |
| P05 | m = 1 (30/30 steps flowing, overstress ≤ 17.3 MPa): Fp 6.4e-15, rate 2.9e-11, det Fp 7.8e-15; m = 3 (≤ 56.3 MPa): 5.2e-15, 1.4e-11, 3.8e-15 | 1e-10; 1e-9; 1e-10 |
| P06 | m = 1: P 6.0e-12, Fp 5.5e-15, p 2.6e-14; m = 3: P 1.8e-12, Fp 3.1e-15, p 2.6e-14 | 1e-11 |
| P07 | flowing m = 1 4.2e-10, m = 3 8.1e-10; elastic 1.1e-10, 1.4e-10 | 1e-6 |
| P08 | D_min: P05 paths 5.4e5 and 1.1e6 J/m³, uniaxial path 1.2e-8 J/m³ | ≥ 0 |
| P09 | FE vs material point 1.2e-11 σ_y | 1e-8 |
| P10 | 21 passed, 1 xfailed | as stated |

Reading. The finite Perzyna law is the small-strain Perzyna return carried to the exponential map: its
rate-independent limit has the derived order 1/m in τ0, it converges at first order in Δt to the closed form of the
uniaxial relaxation problem, and the hand values agree to the printed digits. The full update equations (including
the rate equation) hold to roundoff, it is objective, its tangent is consistent and its FE bar reproduces the
material point. The F1 refactor (shared exponential-map base) left F1 and FE-A unchanged. Level: L1 (material point;
FE bar L2 by FE-A). Not shown: temperature dependence and adiabatic heating (F14), thermal expansion, calibration.
V: none.
