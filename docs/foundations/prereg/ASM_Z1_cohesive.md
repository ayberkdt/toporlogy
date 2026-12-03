# ASM_Z1 — bilinear mixed-mode cohesive law (preregistration)

Preregistered 2026-12-03 10:45 +0300 (clock), base `cdba6d2`, branch `claude/asm-1`. Production code
`src/toporlogy/core/cohesive.py` was written before this record; it was only imported and checked with ruff and mypy
(no numerical evaluation). One change before this record: κ restarts at the current λ at the onset step (a larger
pre-onset separation in another direction must not give instant damage). Tests: `tests/toporlogy/test_cohesive.py`,
written after this record. Package reference: ASM file 08, Z1 and gates Z01–Z06 (interface elements Z2, Z07–Z14:
not in this slice).

## Sources and conventions

Source status: the package's Z1 text is the specification (quadratic nominal-traction initiation, linear softening
δ_f = 2G_c/T, d = δ_f(κ − δ₀)/(κ(δ_f − δ₀)), the frictionless closure variant, the BK formula
G_c = G_Ic + (G_IIc − G_Ic)(G_s/(G_n + G_s))^η). Camanho–Dávila (2002) and Benzeggagh–Kenane (1996) are the named
background; **their texts were not read in this session**. The mixed-mode construction below (common K, effective
separation, mode mix, onset along the current direction, frozen parameters after onset) is derived here; it is claimed
exact only for proportional paths.

Derivations. With one penalty K and δ⁺ = (⟨δ_n⟩, δ_s, δ_t) = λc (|c| = 1), the undamaged traction is Kλc, so the
quadratic criterion gives λ₀ = 1/(K√((c_n/N)² + (c_s/S)² + (c_t/T)²)). On a proportional path (c fixed) t = (1 − d)Kλc
is parallel to δ⁺, |t| = (1 − d)Kλ is linear in λ on the softening branch ((1 − d)λ = λ₀(λ_f − λ)/(λ_f − λ₀)), and the
work to full separation is ∫(1 − d)Kλ dλ = ½Kλ₀λ_f = G_c(B) with λ_f = 2G_c/(Kλ₀). The work splits as ∫t_n dδ_n = c_n²
G_c (mode I) and (c_s² + c_t²)G_c (shear), so B = c_s² + c_t² is the energy ratio G_s/(G_n + G_s). Pure modes: c = e_n
→ λ₀ = N/K, λ_f = 2G_Ic/N (the package's pure-mode law); c = e_s → S/K, 2G_IIc/S.

Energy identity (derived here, valid for steps with δ_n ≥ 0 at both ends): with ψ = ½(1 − d)Kλ² and D = ½Kλ₁²Δd,

    t₁·Δδ − Δψ − D = (d₀ − d₁) K δ₁·Δδ + ½(1 − d₀) K |Δδ|².

## Synthetic parameters

K = 1e14 Pa/m, N = 30 MPa, S = T = 60 MPa, G_Ic = 280 J/m², G_IIc = 790 J/m², η = 2, k = 0 (λ₀,I = 3e-7 m,
λ_f,I = 1.8667e-5 m).

## Checks

| ID | Check | Threshold |
|---|---|---|
| Z01 | Pure modes I, II, III (δ along e_n, e_s, e_t): traction at δ = λ₀ equals the strength; work ∫t·dδ (trapezoid on a grid containing λ₀ and λ_f, path to 1.1λ_f) equals G_Ic, G_IIc, G_IIc; traction 0 beyond λ_f | 1e-12 rel (peak); 1e-10 rel (work); exact 0 |
| Z02 | Unload/reload (mode I and θ = 45°): unloading to 0 and reloading below κ follow t = (1 − d₁)Kδ⁺ with d, κ unchanged (bitwise); reloading past κ rejoins the softening line | 1e-12 rel; bitwise |
| Z03 | Compression: virgin δ_n < 0 → t_n = Kδ_n, d = 0; after mode-I damage d₁, t_n = Kδ_n (undamaged closure) and the shear traction (1 − d₁)Kδ_s; compression adds nothing to λ | 1e-14 rel; d bitwise |
| Z04 | Proportional mixed mode, c = (cos θ, sin θ, 0), θ ∈ {15°, 30°, 45°, 60°, 75°}, and c = (cos 45°, sin 45°/√2, sin 45°/√2): quadratic criterion at δ = λ₀c equals 1; work = BK G_c(sin²θ) computed in the test; mode-I share ∫t_n dδ_n / W = cos²θ | 1e-12; 1e-10 rel; 1e-10 |
| Z04n | Negative control: the work of θ = 45° differs from the linear mix ½(G_Ic + G_IIc) by > 1e-2 (the BK exponent η = 2 matters) | > 1e-2 |
| Z05 | Non-proportional random path (40 steps): D ≥ 0 and d non-decreasing at every step; `mode_mix_drift` printed (declared: energy NOT verified for such paths) | D ≥ 0 exactly; monotone |
| Z06 | Tangent vs central FD of t (δ-scale steps h ∈ {1e-11, …, 1e-14} m) at loading (mixed), unloading and compression-plus-shear states; symmetry; at λ = κ_n exactly the secant | 1e-6 rel; bitwise symmetric; bitwise |
| Z07e | Energy identity above on opening paths (mixed, 30 steps with unload/reload) | 1e-10 rel to max(\|t·Δδ\|, ψ, D) |
| Z08r | Refusals: λ_f ≤ λ₀ in any pure mode (K too small), non-positive K, N, S, T, G, η, k ∉ [0, 1) → ValueError; committed d > 1 − k, λ_f ≤ λ₀ with λ₀ > 0, κ < 0, non-finite or non-(n, 3) δ → InadmissibleState | exact |
| Z09b | Batch of 8 vs single calls; units (K, N, S, G × 1e-6: traction × 1e-6, state unchanged) | 1e-13; 1e-12 rel |

Notes written before the run. Z01/Z04 work: the traction is piecewise linear in the path parameter with kinks at λ₀
and λ_f, which are grid points, so the trapezoid rule is exact to round-off. Z05 shows only admissibility (D ≥ 0, no
healing), not the correct energy for a changing mode mix.

Run: `python -m pytest tests/toporlogy/test_cohesive.py -q -s -p no:randomly -p no:cacheprovider`; log
`docs/olcumler/asm_z1_ilk_kosu.txt`. Not claimed: interface elements, DCB/ENF/MMB, contact, friction, distinct
penalties per direction, variable-mode energy, experimental validity.

## Result (written after the runs, 2026-12-03)

**Run 1** (`docs/olcumler/asm_z1_ilk_kosu.txt`, commit `63b845a`): 8 passed, 1 failed. Z06 failed on bitwise symmetry:
the loading tangent had |C − Cᵀ| = 1.2e-4 Pa/m on entries ~1e14. Cause (implementation): the correction
`s[:, None, None] * dp[:, :, None] * dp[:, None, :]` evaluates left to right as (s·δ_i)·δ_j, which rounds differently
from (s·δ_j)·δ_i. Fix in `core/cohesive.py`: the outer product δ⁺⊗δ⁺ is formed first, then scaled. **Run 2**
(`asm_z1_kosu2.txt`): 9 passed. No threshold or test was changed.

| ID | Measured | Threshold |
|---|---|---|
| Z01 | peak 0; work 7.2e-16 rel; traction beyond λ_f exactly 0 | 1e-12; 1e-10; exact 0 |
| Z02 | secant and rejoin 2.6e-14; d, κ unchanged (bitwise) | 1e-12; bitwise |
| Z03 | virgin 0; damaged (d₁ = 0.9761) 0; d bitwise | 1e-14 |
| Z04 | initiation 4.4e-16; work 6.8e-15 rel; mode-I share 1.1e-16 | 1e-12; 1e-10; 1e-10 |
| Z04n | 0.313 relative difference from the linear mix | > 1e-2 |
| Z05 | min D = 0, d monotone; max mode-mix drift 0.998 (energy not verified) | D ≥ 0; monotone |
| Z06 | FD: loading 1.1e-8, unloading 3.5e-12, compression + shear 1.5e-11; symmetric (bitwise, run 2); secant at κ (bitwise) | 1e-6; bitwise; bitwise |
| Z07e | 4.3e-16 | 1e-10 |
| Z08r | all refusals raised | exact |
| Z09b | batch 0; units 5.0e-15 | 1e-13; 1e-12 |

Reading. The law reproduces the pure-mode bilinear laws and, on proportional paths, the BK toughness and the energy
split to round-off; the energy identity holds on opening paths with unload/reload. The Z05 drift of 0.998 shows that
random paths change the mode mix almost completely after onset: the frozen-parameter rule keeps the law admissible
there, but its dissipated energy is not compared with any variable-mode law. Level: L1 (interface material point).
Not shown: interface element and its integration (Z2), DCB/ENF/MMB structural tests, contact/friction, the
Camanho–Dávila text (not read). V: none.
