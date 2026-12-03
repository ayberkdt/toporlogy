# ASM_H2 — finite-strain Maxwell viscoelasticity, Hencky branches, exponential map (preregistration)

Preregistered 2026-12-03 12:41 +0300 (clock), base `b7da634` (the F2 preregistration commit, which holds the log Fréchet rename), branch `claude/asm-1`.
Production code written before this record and only imported and checked with ruff and mypy:
`src/toporlogy/core/finite_viscoelastic.py` (`FiniteMaxwellHencky`) and the rename of the log Fréchet helper in
`core/finite_plasticity.py` to the public `log_frechet_tensor` (all uses updated). Tests:
`tests/toporlogy/test_finite_viscoelastic.py`, written after this record. Package reference: ASM file 03, H2, checks
H12–H15 (H15: restart and the horizontal temperature shift at constant temperature; non-isothermal steps are covered
by the shift's own record, thermoviscoelastic heat is not implemented).

## Source and derivation

Model as specified in the package text: Ψ = Ψ_eq + Ψ_neq(Fe), F = Fe Fv, det Fv = 1, Lv = dev(sym Me)/(2η_v),
exponential update, implicit. Sources R04, R19, R20 were **not read**. Choices of this slice (declared): deviatoric
Hencky branch energy ψ_i = μ_i ‖dev ln Ue‖² (no volumetric branch energy, so no volumetric relaxation), zero viscous
spin, equilibrium law any physical H1 law (`MooneyRivlin` in the tests). The reduction to a scalar factor
dev εe_{n+1} = dev εe_tr/(1 + Δt/τ_i), τ_i = η_i/μ_i, and the exact relaxation under a held deformation
dev εe(t) = dev εe(0⁺) e^(−t/τ_i) are derived in the module docstring; V06 checks them against the full update
equations written independently (scipy logm/expm, Mandel stress).

## Parameters

Equilibrium Mooney–Rivlin C10 = 0.3 MPa, C01 = 0.05 MPa, κ = 50 MPa (μ0 = 0.7 MPa). One branch: μ1 = 0.5 MPa,
η1 = 5 MPa·s (τ1 = 10 s). Two branches: μ = (0.5, 0.2) MPa, τ = (10, 1) s.

## Checks

| ID | Check | Threshold |
|---|---|---|
| V01 | Δt = 0 probe after a history: Fv bitwise unchanged; P vs the independent elastic formula (F S_eq Fᵀ + Σ 2μ_i dev(½ logm(F Cv⁻¹ Fᵀ))) F⁻ᵀ. Δt = 1e14 τ: P vs the equilibrium law alone | bitwise; 1e-12 rel; 1e-12 rel |
| V02 | Small amplitude (H12): simple shear γ0 = 1e-6 applied at Δt = 0 and held for 5τ1 in N steps: τ12 vs (μ0 + μ1 e^(−t/τ1)) γ0, e(N) = max \|τ12 − ref\|/(μ1 γ0), N ∈ {50, 100, 200, 400}: ratios e(N)/e(2N) | ∈ [1.6, 2.4] |
| V03 | Finite extension relaxation (H12): F̄ = diag(1.5, 1.5^−½, 1.5^−½) and a general F̄ (shear, det F̄ = 1.08) applied at Δt = 0 and held: (a) branch Kirchhoff stress equals (1 + Δt/τ_i)^(−n) τ_br(0⁺) at every step (one and two branches); (b) vs the exact e^(−t/τ) solution (one branch), N ∈ {50, 100, 200, 400} over 5τ1: ratios | 1e-12 rel; ∈ [1.6, 2.4] |
| V04 | Dissipation (H13): two sinusoidal closed cycles I → F̄ → I (general F̄, period 2τ1): D ≥ 0 at every step, ΣD > 0; work balance e(N) = \|Σ ½(P_n + P_{n+1}):ΔF − (ψ_end − ψ_0) − ΣD\|/ΣD for N ∈ {100, 200, 400} steps: e(N)/e(2N); pure rotation after the jump (F_k = R(θ_k) F̄, θ to 2π): τ_k = R τ_held(t_k) Rᵀ and Fv equal to the held history | ≥ 0, > 0; ratios ≥ 1.6; 1e-11 rel |
| V05 | det Fv − 1 over V03, V04 histories (both branches); det F ≤ 0 or NaN raises InadmissibleState | 1e-10; raises |
| V06 | Full residual on a random non-proportional path (30 steps, Δt = 0.5 s, two branches): ‖Fv_{n+1} − expm(Δt dev Me/(2η)) Fv_n‖/‖Fv_n‖ with Me = 2μ dev(½ logm(FeᵀFe)) from the returned Fv; P vs (F S_eq Fᵀ + Σ Fe Ce⁻¹ Me Feᵀ) F⁻ᵀ | 1e-10; 1e-10 rel |
| V07 | dP/dF vs central FD (as ASM_F1 F07) at relaxing states (one and two branches) and at a Δt = 0 probe | 1e-6 rel |
| V08 | Superposed rotation Q_k on the V06 path: P(QF) = Q P(F), Fv unchanged | 1e-11 rel |
| V09 | Restart: 10 + 10 steps equals 20 (bitwise); a failed update leaves the state bitwise; batch of 6 equals single calls; WLF shift at constant T equals the isothermal model with Δt/a_T; refusals (unit-modulus NeoHooke as equilibrium, μ/η length mismatch, η ≤ 0, missing step) | bitwise; bitwise; 1e-12 rel; 1e-13 rel; raises |
| V10 | FE: `HistoryProblem`, perturbed 2 × 2 × 2 H8, boundary prescribed affine F̄ (general) at Δt = 0, then held 10 steps: interior nodes affine; S at every point vs the material point | 1e-10 rel; 1e-9 rel |

Run: `python -m pytest tests/toporlogy/test_finite_viscoelastic.py -q -s -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_h2_ilk_kosu.txt`. Not claimed: volumetric relaxation, non-Hencky branches, thermoviscoelastic heat,
calibration to any polymer, non-isothermal finite-strain paths, polyconvexity or stability of the combined law.

## Result (written after the run, 2026-12-03)

Preregistration commit `e1e4325`. Before that commit the V10 solver tolerance in the test was set to 1e-11 (the value
FE-A A03 used; the record does not fix it).

**Run 1** (`docs/olcumler/asm_h2_ilk_kosu.txt`): 9 passed. No change after the run, no threshold changed. The log
Fréchet rename was regressed with F2 P10 (`docs/olcumler/asm_f2_p10_kosu.txt`: F1 and FE-A unchanged).

| ID | Measured (run 1) | Threshold |
|---|---|---|
| V01 | Δt = 0: Fv bitwise unchanged, P vs elastic formula 2.4e-17; Δt = 1e14 τ: P vs equilibrium 3.2e-17 | bitwise; 1e-12; 1e-12 |
| V02 | e(N) = 1.77e-2, 9.01e-3, 4.55e-3, 2.29e-3; ratios 1.960, 1.980, 1.990 | [1.6, 2.4] |
| V03 | (a) worst 1.7e-14 (one and two branches, uniaxial and general F̄); (b) ratios 1.960, 1.980, 1.990 (both F̄) | 1e-12; [1.6, 2.4] |
| V04 | D_min = 0.41, 0.016, 5.9e-4 J/m³ (> 0 at every step), ΣD ≈ 1.35e5–1.38e5 J/m³; e(N) = 5.97e-3, 2.23e-3, 9.23e-4, ratios 2.68, 2.41; rotation: τ 1.8e-14, Fv 2.3e-15 | ≥ 0, > 0; ≥ 1.6; 1e-11 |
| V05 | max \|det Fv − 1\| 2.7e-14; det F < 0 and NaN raise | 1e-10; raises |
| V06 | Fv residual 1.2e-15, P residual 1.3e-15 | 1e-10; 1e-10 |
| V07 | one branch Δt = 1: 2.0e-10, Δt = 0: 3.5e-10; two branches 2.9e-10, 2.2e-10 | 1e-6 |
| V08 | P 4.3e-14, Fv 3.9e-15 | 1e-11 |
| V09 | restart and failed update bitwise; batch vs single 0; WLF (a_T = 1.344e-5 at 320 K) vs Δt/a_T 0; refusals raised | as stated |
| V10 | interior u 1.9e-14, S 3.8e-13 | 1e-10; 1e-9 |

Reading. The finite Maxwell law relaxes exactly as its backward-Euler factor at finite stretch (uniaxial and general
F̄, one and two branches), converges at first order to the exact exponential relaxation, satisfies the full
multiplicative flow equations written independently to roundoff, dissipates at every step, is objective, has a
consistent tangent, restarts bitwise and reproduces the material point in `HistoryProblem` on a distorted mesh.
V02's small-amplitude case matches the linear Maxwell solution. Level: L1 (material point; FE patch L2 by FE-A). Not
shown: volumetric relaxation, non-Hencky branches, thermoviscoelastic heat, non-isothermal paths, calibration to
any polymer; the sources R04, R19, R20 were not read. V: none.
