# ASM_P1 — variational phase-field fracture, AT1/AT2, spectral split, staggered bound-constrained solve (preregistration)

Preregistered 2026-12-03 12:59 +0300 (clock), base `df2cc08`, branch `claude/asm-1`. Production code written before
this record and only imported and checked with ruff and mypy: `src/toporlogy/core/phase_field.py` (degradation,
crack density functions, spectral and no-split energies with tangents) and `src/toporlogy/fem/mesh/phase_field.py`
(`PhaseFieldProblem`: energy, residuals and tangent blocks as derivatives of Π, convex Newton for u, projected
Newton with ε-active sets for d under lower ≤ d ≤ 1, staggered load step with rollback). Tests:
`tests/toporlogy/test_phase_field.py`, written after this record. Package reference: ASM file 09, P1, gates P01–P06
(P07–P15: task P2/P3, not in this slice, except the rollback part of P11 and the energy decrease of P12, which are
cheap here and are checked as observations of the solver, not as P2 completions).

## Model and source

As specified in the package text (file 09): Π(u, d) = ∫ [g(d) ψ⁺(ε) + ψ⁻(ε) + (Gc/c_w)(w(d)/ℓ + ℓ|∇d|²)] dV − W_ext,
g = k + (1 − k)(1 − d)², AT2 w = d², c_w = 2; AT1 w = d, c_w = 8/3; spectral split ψ± = λ/2⟨tr ε⟩±² + μ Σ⟨ε_a⟩±².
Sources R14–R16 were **not read**. Declared choices: same nodal interpolation for u and d (independent DOFs), full
quadrature of the mesh's default degree, plane strain in 2-D, irreversibility as the bound d ≥ d_committed (the
variational inequality; the history-field operator split is not implemented), staggered alternating minimisation.
Derived here (module docstrings): the tangent of ε⁺ by divided differences computed by cases and its limit at
repeated eigenvalues; the residual and tangent blocks; the closed forms below.

## Closed forms (derived here)

1-D AT2 profile on [−L, L] with d(0) = 1 and natural ends: d = cosh((L − |x|)/ℓ)/cosh(L/ℓ), fracture energy per unit
width Gc tanh(L/ℓ) (→ Gc; the package's exp(−|x|/ℓ) is the L → ∞ limit). 1-D AT1 profile: d = (1 − |x|/(2ℓ))² on
|x| ≤ 2ℓ, 0 outside (d ≥ 0 active), energy Gc. Homogeneous uniaxial strain ε = e e₁⊗e₁, M = λ + 2μ, ψ = M e²/2
(spectral split: ψ⁺ = ψ for e > 0, ψ⁺ = 0 for e < 0): AT2 d = 2(1 − k)ψ⁺/(2(1 − k)ψ⁺ + Gc/ℓ) (no threshold); AT1
d = max(0, 1 − 3Gc/(16(1 − k)ℓψ⁺)), threshold e_c = √(3Gc/(8(1 − k)Mℓ)); σ₁₁ = g(d) M e (tension) or M e (spectral
compression). Pure shear ε = γ/2(e₁⊗e₂ + e₂⊗e₁): ψ⁺ = ψ⁻ = μγ²/4, σ₁₂ = (g(d) + 1) μγ/2 (residual shear of the split).

## Parameters

E = 210 GPa, ν = 0.3, Gc = 2.7 kJ/m², k = 1e-9 unless stated. Profiles: ℓ = 0.1 m, strip of one element height
0.05 m, AT2 half-length L = 10ℓ, AT1 L = 5ℓ, h/ℓ ∈ {1, 1/2, 1/4, 1/8} (Q4). Homogeneous checks: unit box 2 × 2 × 2
H8 with perturbed interior nodes, every boundary node prescribed u = εX, ℓ = 0.1 m. Two-dimensional non-homogeneous
check: 1 × 0.5 m, Q4 8 × 4 perturbed, plane strain, ℓ = 0.1 m, bottom u_y = 0 (u_x = 0 at the left bottom node), top
u_y = s δ₀ x/1 m with δ₀ = e_c · 0.5 m (AT1-scale threshold strain of the material at the right edge for s = 1).

## Checks

| ID | Gate | Check | Threshold |
|---|---|---|---|
| PF01 | P01 | d = 0: K_uu equals the `ElasticProblem` stiffness (same D) on perturbed Q4 and H8 meshes (max abs diff / max abs entry); u from `solve_u` with prescribed boundary values (tension and compression regions) equals the linear elastic solution from that stiffness; an AT1 step below threshold (max ψ⁺ a few per cent of the AT1 critical density) keeps d = 0 bitwise and u elastic | 1e-12; 1e-10 rel; bitwise, 1e-10 rel |
| PF02 | P02 | AT2 profile (u = 0, d = 1 on the middle node line): e_E(h) = \|Γ_h − Γ\|/Γ with Γ = Gc · width · tanh(L/ℓ), Γ_h ≥ Γ (minimisation over a subspace, −1e-12 rel allowed), nodal max error; orders of e_E for the pairs (1/2, 1/4), (1/4, 1/8) | e_E ≤ 2e-2 at h/ℓ = 1/4 and 1/8; orders ∈ [1.8, 2.2]; nodal ≤ 5e-3 at 1/8 |
| PF03 | P03 | AT1 profile as PF02 (bound d ≥ 0 active outside the support): e_E ≤ 2e-2 at 1/4 and 1/8, Γ_h ≥ Γ, order of the pair (1/4, 1/8) ≥ 1.5, nodal ≤ 1e-2 at 1/8, d = 0 exactly at nodes with \|x\| ≥ 2ℓ + 2h, 0 ≤ d ≤ 1. Homogeneous initiation (monotone path in one problem): AT1 at e/e_c ∈ {0.5, 0.99} d = 0 bitwise and σ₁₁ = M e; at {1.01, 1.2, 1.5, 2, 3} d and σ₁₁ vs the closed forms; AT2 at e/e_c ∈ {0.01, 0.5, 1, 2, 3}: d > 0 and vs the closed forms | as stated; bitwise; d 1e-9 abs, σ 1e-9 rel |
| PF04 | P04 | Split at the material point, 200 random strains plus repeated-eigenvalue strains (e I with e = ±1e-3, diag(a, a, b) with both signs) and pure shear: ψ⁺ + ψ⁻ = ψ and σ⁺ + σ⁻ = σ; σ± vs central FD of ψ±; D± vs central FD of σ± (best h; 20 random and the four repeated-eigenvalue strains; pure shear has tr ε = 0 and a zero eigenvalue, a kink of σ±, so it is excluded from the FD set); minor/major symmetry; ψ⁺ = 0 for negative semidefinite, ψ⁻ = 0 for positive semidefinite strains; pure shear ψ⁺ = ψ⁻ = ψ/2; "none": ψ⁺ = ψ, D⁺ = ℂ. FE (homogeneous, AT2): uniaxial compression e = −3e_c keeps d = 0 bitwise with the spectral split and damages with "none" (closed form with ψ); tension +3e_c vs the closed form; pure shear γ: d and σ₁₂ vs the closed forms (residual shear) | 1e-13 rel; 1e-6 rel; 1e-6 rel; 1e-14; exact; 1e-13; 1e-13; bitwise, d 1e-9, σ 1e-9 rel |
| PF05 | P05 | Irreversibility and KKT. Homogeneous AT2 path e/e_c = 2 → 1 → 2 → 3: d stays bitwise at d(2e_c) on unloading and reloading, then equals d(3e_c); KKT residual ≤ tol at every step; negative control `irreversible=False`: d falls to d(e_c). 2-D non-homogeneous AT2 path s = 0.5, 1, 1.5, 2, 1, 0.5, 1.5, 2.5: d_{n+1} ≥ d_n at every node and step (exact comparison), KKT ≤ tol, Π after each staggered half-step non-increasing within a step (P12 observation); negative control decreases somewhere on unloading | bitwise; 1e-9 abs; ≤ 1e-9; exact; ≤ 1e-9; increase ≤ 1e-10 \|Π\|; max decrease > 1e-6 |
| PF06 | P06 | Consistency on perturbed Q4, T3 (2 × 2), H8, T4 (2 × 2 × 1), AT1 and AT2, spectral and none, random u (strain ~1e-3, mixed sign), random d ∈ [0.1, 0.9], u supports on one face: r_u and r_d vs central FD of Π (4 random directions on the free DOFs, best h); K_uu v, K_ud w, K_udᵀ v (= ∂r_d/∂u v), K_dd w vs central FD of the residuals; K_uu and K_dd symmetric | 1e-6 rel; 1e-6 rel; 1e-14 rel |
| PF07 | (P11 part) | Rollback: the 2-D step at s = 2 with `max_stagger=1` raises StepRejected with u, d and the committed damage bitwise unchanged; the retried path equals a fresh problem without the failed attempt (bitwise). Refusals: Gc ≤ 0, ℓ ≤ 0, k ∉ (0, 1), ν = 0.5, model "AT3", split "voldev", prescribed damage below the committed damage | bitwise; raises |

Run: `python -m pytest tests/toporlogy/test_phase_field.py -q -s -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_p1_ilk_kosu.txt`. Not claimed: P07–P10 structural benchmarks (SENT, SENS, 3-D crack), mesh and ℓ
sensitivity of structural problems, monolithic Newton, path following and snap-back, adaptive stepping, the
history-field split, volumetric–deviatoric split, ductile/thermal/anisotropic extensions (P3), Griffith convergence.

## Result (written after the runs, 2026-12-03)

Preregistration commit `3d4791a`. Before that commit two sentences of this record were made precise (the PF01 AT1
step load is "a few per cent" of the critical density; pure shear is excluded from the PF04 FD set because it sits on
a kink of σ±: tr ε = 0 and a zero eigenvalue).

**Run 1** (`docs/olcumler/asm_p1_ilk_kosu.txt`): 6 passed, 1 failed. PF04 failed in its FD part (σ 1.0, D 4.9e5)
while the identities (3.1e-16) and symmetry (1.9e-16) held. The failing strain is positive definite, where σ⁻ and
D⁻ vanish identically; their analytic values are roundoff (σ⁻ ≈ 3e-8 Pa against σ ≈ 3e8 Pa, D⁻ ≈ 1e-5 Pa against
2μ ≈ 1.6e11 Pa), and the test divided the FD error by these norms. **Test design error**, not an implementation
defect: PF04 is a strict xfail (ledger entry) and its FE part never ran. Post hoc
`test_PF04b_posthoc_fd_relative_to_full_stress_and_stiffness` measures the FD errors relative to ‖σ‖ and ‖ℂ:H‖ and
runs every other PF04 line unchanged (its log line for the split is still labelled "PF04 split", the second one).

**Run 2** (`docs/olcumler/asm_p1_kosu2.txt`): 7 passed, 1 xfailed (PF04). No production change after the
preregistration commit, no threshold changed.

| ID | Measured (run 2; PF01–PF03, PF05–PF07 identical to run 1) | Threshold |
|---|---|---|
| PF01 | K vs `ElasticProblem` Q4 2.3e-16, H8 1.3e-16; u vs elastic 2.5e-16, 4.2e-16; AT1 step (ψ⁺ ≤ 4.9 % / 2.6 % of critical) d = 0 bitwise, u 2.5e-16, 4.2e-16 | 1e-12; 1e-10; bitwise, 1e-10 |
| PF02 | e_E = 4.08e-2, 1.04e-2, 2.60e-3, 6.51e-4 (h/ℓ = 1 … 1/8), orders 1.994, 1.999; Γ_h ≥ Γ; nodal 1.7e-2, 3.9e-3, 9.6e-4, 2.4e-4 | ≤ 2e-2 at 1/4, 1/8; [1.8, 2.2]; ≤ 5e-3 |
| PF03 | AT1 e_E = 3.125e-2, 7.81e-3, 1.95e-3, 4.88e-4 (= (h/ℓ)²/32), order 2.000; nodal ≤ 3.3e-16 (nodally exact); d = 0 beyond 2ℓ + 2h; homogeneous: AT1 d = 0 bitwise below e_c (e_c = 1.8925e-4), worst d 1.3e-12, σ₁₁ 1.4e-11 (AT1 and AT2) | as stated; 1e-9; 1e-9 |
| PF04 (xfail) / PF04b | split sum 3.7e-16, symmetry 1.9e-16, FD σ 2.6e-10, FD D 8.1e-10 (relative to ‖σ‖, ‖ℂ:H‖), ψ⁺ = 0 / ψ⁻ = 0 exact, shear halves 0, "none" 4.4e-17; FE: compression d = 0 bitwise (spectral), "none" d 3.3e-16, tension 4.4e-16, shear d 2.8e-16 and σ₁₂ 5.7e-16 (d = 0.4615, residual shear factor (g + 1)/2 = 0.645) | 1e-13; 1e-14; 1e-6; 1e-6; exact; 1e-13; bitwise, 1e-9 |
| PF05 | homogeneous: unload/reload bitwise, d 1.4e-15, KKT 2.5e-16, negative control 7.7e-13; 2-D: min increment 0 (irreversible), −0.815 (negative control), energy increase within a step ≤ 2.4e-16 \|Π\|, KKT 1.0e-10, staggered iterations 8, 20, 150, 62, 1, 1, 1, 40, d_max = 1 | as stated |
| PF06 | worst over Q4, T3, H8, T4 × AT1/AT2 × spectral/none: r_u 1.7e-11, r_d 7.7e-12, K_uu 9.3e-11, K_ud 6.6e-11, K_udᵀ 1.3e-10, K_dd 2.4e-11; symmetry 1.0e-16 | 1e-6; 1e-14 |
| PF07 | rejected step leaves u, d, committed damage bitwise; retried path bitwise equal to a fresh problem; refusals raised | bitwise; raises |

Reading. The phase-field energy, residuals and tangent blocks are consistent derivatives of one potential on four
element types; with d = 0 the displacement problem is the linear elastic FE problem to roundoff. The AT2 and AT1
profiles converge at second order in h/ℓ to the closed forms (the AT1 obstacle solution is nodally exact here), the
fracture energy is within 0.3 % (AT2) and 0.2 % (AT1) of Gc at h/ℓ = 1/4, the AT1 initiation threshold and the AT2
gradual damage match the homogeneous closed forms, the spectral split keeps compression undamaged and a fully
damaged point keeps half its shear stiffness (documented), and irreversibility is enforced as a bound with KKT
residuals at the solver tolerance, with alternating minimisation decreasing the energy at every half-step. Level:
L1 (material point, 1-D profiles, homogeneous FE and a small 2-D path). Not shown: P07–P10 structural benchmarks,
h/ℓ and ℓ sensitivity of structural problems, monolithic Newton, path following, adaptive steps, P3 extensions.
V: none.
