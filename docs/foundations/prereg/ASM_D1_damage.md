# ASM_D1 — isotropic scalar damage with crack-band regularization (preregistration)

Preregistered 2026-12-03 10:28 +0300 (clock), base `617258a`, branch `claude/asm-1`. Production code
`src/toporlogy/core/damage.py` was written before this record; it was only imported and checked with ruff and mypy
(no numerical evaluation). One docstring correction before this record (compressive onset σ₀/(√2ν), not σ₀/ν: both
lateral principal strains are positive). Tests: `tests/toporlogy/test_damage.py`, written after this record.
Package reference: ASM file 06, gates D01–D08, D10 (D09 notched specimen, D11–D12 GTN: not in this slice).

## Sources and conventions

Source status: the package's own D1 text (file 06) is the specification: linear total-strain softening σ_env(κ) =
σ₀(ε_f − κ)/(ε_f − ε₀), d = 1 − σ_env/(Eκ), triangular total-work convention G_f = h σ₀ ε_f/2, secant unloading,
irreversible d, declared residual stiffness. Bažant–Oh (1983) crack band and Mazars' equivalent strain are the named
background; **their texts were not read in this session**; no equation-by-equation agreement is claimed. Everything
below is derived here and checked only by the tests of this record. Constants are synthetic (concrete-like).

Law (module docstring): σ = (1 − d)ℂ_e:ε, ψ = (1 − d)ψ₀, ε̃ = ‖⟨ε⟩₊‖ (principal strains), κ = max(κ_n, ε̃), d(κ) as
above with ε₀ = σ₀/E, ε_f = 2G_f/(hσ₀) > ε₀ required, d ≤ 1 − k, d ≥ d_n. Uniaxial stress: lateral strains −νε_xx < 0
for ε_xx > 0, so ε̃ = ε_xx and σ_xx = (1 − d)Eε_xx = max(σ_env(ε_xx), kEε_xx) on the envelope. d'(κ) = ε₀ε_f/((ε_f −
ε₀)κ²). Tangent on loading ℂ = (1 − d)ℂ_e − (ℂ_e:ε) ⊗ d' ε⁺/ε̃ (∂ε̃/∂ε = ε⁺/ε̃ because ε̃² = Σ⟨ε_a⟩₊² is a C¹
spectral function with gradient 2ε⁺); secant otherwise; at ε̃ = κ_n exactly the secant (unloading side).

Energy (derived here). With D = ψ₀(ε₁)Δd the discrete identity per step is

    σ₁:Δε − Δψ − D = (d₀ − d₁) ε₁:ℂ_e:Δε + ½(1 − d₀) Δε:ℂ_e:Δε,

and with the trapezoid work ½(σ₀ + σ₁):Δε the per-step balance error is −½(d₁ − d₀) ε₁:ℂ_e:Δε: first order in the
step overall. On the monotonic uniaxial path 0 → 1.2ε_f in N equal strain steps the cumulative relative error
|W − ψ_end − ΣD| / (G_f/h) is (½Eε₀ε_f ln(ε_f/ε₀)/(ε_f − ε₀))·Δε/(G_f/h) + O(Δε²); with the parameters below
N·e_N → 3.3603. Exact dissipation per volume on full softening: ∫ψ₀ dd = ½σ₀ε_f = G_f/h.

FE bar (no snap-back): bar of length L, element length h = L/n_x, one weakened element (σ₀,w = 0.99σ₀, crack-band
formula with its own strength, so its G_f is unchanged); the end displacement u = ε_s h + (σ/E)(L − h) is monotone in
the softening branch iff L < 2EG_f/σ₀² = 2ℓ_ch. Total external work to full separation = G_f A (plus the residual
stiffness contribution, of order k).

## Synthetic parameters

E = 30 GPa, ν = 0.2 (K = 16.667e9, G = 12.5e9 Pa), σ₀ = 3 MPa, G_f = 100 J/m², k = 1e-6; ℓ_ch = EG_f/σ₀² = 0.3333 m.
Material point: h = 0.05 m (ε₀ = 1e-4, ε_f = 1.3333e-3). Bar: L = 0.2 m (< 2ℓ_ch), cross-section 1 m × 1 m
(`box(n_x, 1, 1, 0.2, 1, 1)`, rollers on x = 0, y = 0, z = 0 as in `test_history_more_models._bar`), n_x ∈ {1, 2,
4, 8}, weak element = element 0 (all its integration points), displacement control 0 → 7e-5 m in 700 equal steps
(u_f = 2G_f/σ₀,w = 6.734e-5 m).

## Checks

| ID | Check | Threshold |
|---|---|---|
| D01 | d = 0 below the threshold: random states with ε̃ < ε₀ (virgin): σ vs λ tr ε 1 + 2Gε, tangent vs ℂ_e, d = κ-independent 0 | 1e-14 rel; d exactly 0 |
| D02 | Uniaxial stress (ε_xx controlled, other stresses 0) 0 → 0.5ε_f → 0 → −3ε₀ → 0.5ε_f → 0.8ε_f: unloading and compression follow σ_xx = (1 − d₁)Eε_xx with d, κ unchanged (bitwise); reloading secant until κ₁, then the envelope; σ at 0.8ε_f = σ_env | σ: 1e-10 σ₀ abs; d, κ: bitwise |
| D03 | Uniaxial stress envelope 0 → 1.2ε_f (60 steps): σ_xx vs max(σ_env, kEε) (and Eε before ε₀) | 1e-10 σ₀ abs |
| D04 | FE bar (n_x = 4): external work ∫F du (trapezoid over the 700 steps) vs G_f A; peak force vs σ₀,w A; residual-stiffness contribution reported (k = 1e-4 rerun, difference of the work printed, not thresholded) | 1e-2 rel (package gate); peak 1e-6 rel |
| D05a | Principal strains all ≤ 0 (random): virgin → d = 0 and σ = ℂ_e:ε; from a damaged state d₁ → d unchanged and σ = (1 − d₁)ℂ_e:ε (declared non-unilateral) | 1e-14 rel; d bitwise |
| D05b | Uniaxial compression onset at ε_xx = −ε₀/(√2ν): factor (1 − 1e-9) → d = 0; factor (1 + 1e-9) → d > 0 | exact |
| D06a | Tangent vs central FD of the Voigt stress (engineering strain) on loading states (random 3-D, principal strains ≥ 1e-5 away from 0, ε̃ − κ_n ≥ 1e-5) and on unloading states, min over h ∈ {1e-7, …, 1e-10} | 1e-6 rel |
| D06b | One-sided at onset: at ε̃ = κ_n exactly (re-evaluation at the committed strain) the tangent equals the secant (1 − d)ℂ_e; at the virgin onset ε̃ = ε₀ it equals ℂ_e | bitwise |
| D07a | D ≥ 0 at every step of D02, D03 and a random 3-D path; identity above per step | D ≥ 0 exactly; identity 1e-10 rel to max(\|σ:Δε\|, ψ_n, ψ_{n+1}, D) |
| D07b | Cumulative balance on 0 → 1.2ε_f, N = 1000, 2000: e_N = \|W_trap − ψ_end − ΣD\|/(G_f/h) | N·e_N ∈ [3.2, 3.5] at N = 2000; e₁₀₀₀/e₂₀₀₀ ∈ [1.9, 2.1] |
| D08a | Mesh: n_x ∈ {1, 2, 4, 8}: each work within 1e-2 of G_f A; pre-peak force identical to EAu/L | 1e-2 rel; 1e-10 rel |
| D08b | `crack_band_width`: unit cube along x → 1, along (1,1,0) → √2, along (1,1,1) → √3; hexahedron sheared by x += 0.5z along x → 1.5; zero normal refused | 1e-15 abs; ValueError |
| D10 | Refusals: h ≥ 2ℓ_ch (ε_f ≤ ε₀), σ₀ ≤ 0, G_f ≤ 0, h ≤ 0, k ∉ (0, 1), K or G ≤ 0 → ValueError; per-point array of the wrong length at a call → ValueError; committed d > 1 − k, κ < 0, non-finite strain → InadmissibleState; plane stress → ValueError | exact |
| D11 | Batch of 8 points vs single calls; plane strain `evaluate` vs 3-D update (in-plane block, σ_zz diagnostic); units (Pa → MPa, G_f J/m² → MJ/m²: stress × 1e-6, d and κ unchanged); per-point arrays filled with the scalar values vs scalar parameters | 1e-13 / 1e-14 / 1e-12 / bitwise |

Notes written before the run. D04/D08a: the force–displacement curve of the bar is piecewise linear (elastic, linear
softening of the weak element with elastic unloading of the others, residual), so the trapezoid rule is exact except
in the two steps containing the kinks; the 1e-2 gate has a wide margin. D08a covers 1-D localization in a straight bar
only: element aspect ratio and orientation sensitivity (package D08) and a notched specimen (D09) are **not** done.

Run: `python -m pytest tests/toporlogy/test_damage.py -q -s -p no:randomly -p no:cacheprovider`; log
`docs/olcumler/asm_d1_ilk_kosu.txt`. Not claimed: unilateral (tension-only) behaviour, spectral split, mesh
objectivity in 2-D/3-D, gradient or nonlocal regularization, ductile damage, experimental validity.
