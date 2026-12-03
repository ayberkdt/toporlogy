# ASM_H1 — physical hyperelastic laws (preregistration)

Preregistered 2026-12-03 09:48 +0300 (clock), base `e5daa52`, branch `claude/asm-1`. Production code
`src/toporlogy/core/hyperelastic.py` was written before this record; it was only imported and checked with ruff and
mypy (no numerical evaluation). Tests: `tests/toporlogy/test_hyperelastic.py`, not yet written. Package reference:
ASM file 03 (H01–H11) and the applicable T0 checks of file 02 (T01–T04, T07, T08, T12).

## Sources and conventions

Source status: the energies are the ones written in ASM file 03 (Mooney–Rivlin, the Ogden form Σ 2μ_i/α_i² (…), Gent,
the five-term Arruda–Boyce coefficients (1/2, 1/20, 11/1050, 19/7000, 519/673750), the tension-only exponential fibre
term). Bower, *Applied Mechanics of Solids* §3.5 (R04) is the named reading reference; **its full text was not read
in this session**, so no claim of equation-by-equation agreement with it is made. The derivatives below are derived
here by hand and checked only by the tests of this record.

Finite-strain contract of `core/constitutive.py`: input H = F − I, output S (Voigt, physical shear) and ℂ = ∂S/∂E
(Voigt, engineering shear); ψ per unit reference volume. Tension positive. Physical parameters (Pa); all constants in
the tests are synthetic.

Decoupled energy ψ = ψ_iso(Ī₁, Ī₂) + U(J) [+ ψ_f(I₄)], C̄ = J^(−2/3)C, U = ½κ(ln J)². With 𝕀_C⁻¹ = ½(C⁻¹_ik C⁻¹_jl +
C⁻¹_il C⁻¹_jk), A⊗B the outer product with the first pair the differentiated component:

    ∂Ī₁/∂C = J^(−2/3)(I − Ī₁ʳ/3 C⁻¹),  Ī₁ʳ = tr C
    ∂²Ī₁/∂C² = J^(−2/3)[−⅓(I⊗C⁻¹ + C⁻¹⊗I) + (I₁/9) C⁻¹⊗C⁻¹ + (I₁/3) 𝕀_C⁻¹]
    ∂Ī₂/∂C = J^(−4/3) X,  X = I₁ I − C − ⅔ I₂ C⁻¹
    ∂²Ī₂/∂C² = J^(−4/3)[I⊗I − 𝕀 − ⅔ C⁻¹⊗(I₁I − C) + ⅔ I₂ 𝕀_C⁻¹ − ⅔ X⊗C⁻¹]
    ∂J/∂C = ½J C⁻¹,  ∂²J/∂C² = J(¼ C⁻¹⊗C⁻¹ − ½ 𝕀_C⁻¹),  ∂I₄/∂C = a₀⊗a₀
    S = 2 Σ ψ_k ∂k/∂C,   ℂ = 4[Σ ψ_k ∂²k/∂C² + Σ ψ_kl ∂k/∂C ⊗ ∂l/∂C]

Ogden: Σ c_i (w_i t_i − 3), c_i = 2μ_i/α_i², p = α_i/2, t = tr C^p, w = J^(−2p/3):
∂(wt)/∂C = w p (C^(p−1) − t/3 C⁻¹); ∂²(wt)/∂C² = w p [𝔻 − (p/3)(C^(p−1)⊗C⁻¹ + C⁻¹⊗C^(p−1)) + (p t/9) C⁻¹⊗C⁻¹ +
(t/3) 𝕀_C⁻¹], 𝔻 = ∂C^(p−1)/∂C from `spectral_frechet` (exact at repeated eigenvalues). Check p = 1 reproduces the Ī₁
formula (done by hand). Small-strain shear modulus in this convention: μ₀ = Σ μ_i (small simple shear γ: Σλ^α − 3 =
α²γ²/4 + O(γ³), so ψ = μγ²/2), hence admissibility μ_i > 0 for either sign of α_i (corrected in the code before this
record; the first draft required μ_i α_i > 0, which belongs to the other Ogden convention).

Arruda–Boyce μ₀ = 2ψ'(3) = μ(1 + 3/(5N) + 99/(175N²) + 513/(875N³) + 42039/(67375N⁴)).

## Independent oracles

* Torch float64 autograd of energies written in the test file from the energy definitions only (C = I + 2E from the
  Voigt E; Ogden through `torch.linalg.eigvalsh`, used only at states with distinct principal stretches).
* Closed-form incompressible homogeneous stresses (derived here, J = 1 so U' = 0 and σ is the isochoric part):
  uniaxial F = diag(λ, λ^(−1/2), λ^(−1/2)): σ₁₁ − σ₂₂ = 2(λ² − λ⁻¹)(W₁ + W₂/λ); equibiaxial F = diag(λ, λ, λ⁻²):
  σ₁₁ − σ₃₃ = 2(λ² − λ⁻⁴)(W₁ + λ²W₂); pure shear F = diag(λ, 1, λ⁻¹): σ₁₁ − σ₃₃ = 2(λ² − λ⁻²)(W₁ + W₂), W_k = ∂ψ/∂Ī_k
  at Ī₁ = Ī₂ of that state; Ogden: τ₁ − τ₂ = Σ (2μ_i/α_i)(λ₁^α_i − λ₂^α_i) for the principal stretches.
* Cross-implementation: the legacy `neo_hooke_response` (unit modulus, U = ½κ(J−1)²). At J = 1 both U give U' = 0 and
  the same volumetric tangent κ C⁻¹⊗C⁻¹, so MooneyRivlin(C10 = μ/2, C01 = 0, κ) must equal it at isochoric states.
* Central differences of the production S (tangent check independent of the oracle).

## Synthetic parameters

μ-scale 1 MPa, κ = 50 MPa (κ/μ = 50): MooneyRivlin(C10 = 0.4 MPa, C01 = 0.1 MPa); Ogden(μ = (0.6, 0.004, 0.012) MPa,
α = (1.3, 5.0, −2.0)); Gent(μ = 1 MPa, J_m = 5); ArrudaBoyce(μ = 1
MPa, N = 8); FiberTension(MooneyRivlin above, k₁ = 2 MPa, k₂ = 1.5, a₀ = (1, 1, 0)/√2). Random states: F = R U with U
SPD, principal stretches uniform in [0.75, 1.35], R a random proper rotation; per-test seeds from the test name
(crc32, the `_rng_per_test` pattern). 12 random states per law unless stated.

## Checks

Relative error = max|a − b| / max|b| (absolute where b = 0 as stated).

| ID | Check | Threshold |
|---|---|---|
| H01 | ℂ at H = 0 equals K 1⊗1 + 2μ₀ I_dev (Voigt, engineering shear) with the law's documented μ₀ and κ; for ArrudaBoyce also μ₀ equals 2∂ψ/∂Ī₁ at 3 from the torch oracle | 1e-12 relative to max(κ, μ₀) |
| H02 (T01) | S = 0 and ψ = 0 at H = 0 | abs ≤ 1e-12 μ₀ (S), ≤ 1e-12 μ₀ (ψ) |
| H03a | S and ψ vs the torch energy oracle, random states, 3-D, every law | S: 1e-10 rel to max\|S\|; ψ: 1e-10 rel |
| H03b | ℂ vs the torch Hessian, same states | 1e-9 rel to max\|ℂ\| |
| H03c | closed-form incompressible uniaxial / equibiaxial / pure shear stress differences (λ ∈ {0.8, 1.2, 1.5}; Gent within its domain) | 1e-10 rel |
| H04 (T03) | Q F for random proper Q: ψ, S unchanged; σ(QF) = Q σ Qᵀ | 1e-10 rel |
| H05 | Gent: Ī₁ − 3 ≥ J_m raises InadmissibleState (uniaxial stretch beyond lock-up); a state with (Ī₁ − 3)/J_m = 0.99 evaluates finite | exact (raise / finite) |
| H06 | Ogden at exactly repeated stretches (F = R diag(λ, λ, λ⁻²)R ᵀ and λ = 1 + 1e-9 perturbation): (a) Ogden(μ, α = 2) equals MooneyRivlin(C10 = μ/2, C01 = 0) in S and ℂ, including repeated states; (b) ℂ vs central FD of S (h = 1e-3 … 1e-7 relative, min over h); (c) the three-term law with α = −2 stays finite at the repeated states | (a) 1e-12 rel; (b) 1e-6 rel; (c) finite |
| H07 | MooneyRivlin(μ/2, 0, κ) vs legacy `neo_hooke_response` at isochoric states (det F = 1 by construction) | 1e-10 rel |
| H08 | plane stress: refused with ValueError (not implemented for these laws) | exact |
| H09 | mixed nearly incompressible patch | NOT IN THIS SLICE (no physical finite-strain FE exists) |
| H10 | fibre: (a) material-frame rotation, a₀' = Qa₀, C' = QCQᵀ gives the same ψ and S' = QSQᵀ; (b) rotation Q about a₀ (same a₀; material symmetry of transverse isotropy): ψ(F Qᵀ) = ψ(F), S(FQᵀ) = Q S Qᵀ; (c) I₄ ≤ 1 at all points: S, ℂ equal the base law exactly; (d) I₄ > 1: S, ℂ vs torch oracle with relu | (a, b) 1e-10 rel; (c) exact equality; (d) S 1e-10, ℂ 1e-9 rel |
| H11 | negative controls: (a) production S vs the oracle's ∂ψ/∂F (a PK1 stress) at a finite rotation-plus-stretch state differs by > 1e-3 rel (the comparison detects the wrong measure); (b) an oracle energy with U = ½κ(J−1)² instead of ½κ(ln J)² differs from the production ℂ by > 1e-3 rel at J = 1.2 | > 1e-3 |
| T02 | virtual work: P:δF = S:δE with P = F S, δE = sym(Fᵀ δF), random δF | 1e-12 rel |
| T04 | ℂ vs central FD of S along 6 random symmetric directions, min over h = 1e-3 … 1e-7 (relative to the strain scale), every law | 1e-6 rel |
| T06 | closed elastic loop: work ∫S:dE along a closed three-segment piecewise-linear path in E (0 → E₁ → E₂ → 0), trapezoid with 2¹⁰ sub-steps per segment | \|W\| ≤ 1e-6 ψ_max |
| T07 | units: parameters in Pa vs MPa (×1e−6), same H: S, ℂ, ψ scale by 1e−6 | 1e-13 rel |
| T08 | refusals: det F ≤ 0 and non-finite H → InadmissibleState; small kinematics, invalid parameters (μ ≤ 0, κ ≤ 0, J_m ≤ 0, N ≤ 0, α = 0, mismatched lists, zero fibre direction) → ValueError | exact |
| T12 | batch of 12 points vs a loop of single-point calls | 1e-13 rel |
| PS | plane strain (F₃₃ = 1): S and ℂ equal the in-plane block of the 3-D call with the embedded H | 1e-14 rel |

T06 note written before the run: a hyperelastic law has exactly zero work around a closed path; with the trapezoid
rule the error is O(Δ²), so the threshold is the stated 1e-6 ψ_max at 2¹⁰ sub-steps per segment.

Run: `python -m pytest tests/toporlogy/test_hyperelastic.py -q -p no:randomly`; log
`docs/olcumler/asm_h1_ilk_kosu.txt`. Not claimed: polyconvexity, exact incompressibility, plane stress, FE use,
experimental validity of any parameter.

## Result (2026-12-03)

**First run** (`docs/olcumler/asm_h1_ilk_kosu.txt`, test file as committed in `e6d5123`): 69 passed, 2 failed.

1. `test_h01_small_strain_tangent[fiber]` — implementation (precision): I₄ was formed as a₀·C a₀ with C = I + 2E and
   a normalised a₀ = (1, 1, 0)/√2, so at H = 0 the computed I₄ was 1 + 1 ulp and the tension-only switch added the
   fibre tangent at the reference state. Fixed in the code: I₄ − 1 = a₀·(C − I)a₀ (no a₀·a₀ term), the repository's
   rule of forming strain measures without subtracting I. Threshold unchanged.
2. `test_h10c_fiber_inactive_in_compression_equals_base` — test design: its third case (fibre stretch 1.0) is on
   the switch I₄ = 1, not in compression as the check states; after fix 1 the computed I₄ − 1 there is still a
   round-off positive value, so the stress equals the base law but the one-sided tangent from above applies (second
   run `asm_h1_kosu2.txt`: 70 passed, 1 failed, same test). Kept as a strict xfail with a ledger entry
   (`docs/vv_kutugu.json`); post hoc check `test_h10c_posthoc_strict_compression_and_the_switch_point`: strictly
   compressive states (stretch 0.9, 0.97, 0.999) equal the base law exactly; at the switch the stress equals the base
   law to 1e-12 rel and the tangent is one of the two one-sided tangents.

Third run (`asm_h1_kosu3.txt`): 71 passed, 1 xfailed. No threshold was changed.

Measured maxima (`docs/olcumler/asm_h1_olcum.txt`, same seeds): oracle S ≤ 2.7e-14, ψ ≤ 2.9e-14, ℂ ≤ 4.7e-15 (all
five laws; thresholds 1e-10 / 1e-10 / 1e-9); central-difference tangent ≤ 5.4e-9 (threshold 1e-6).

| ID | Result |
|---|---|
| H01, H02 | pass (fibre after fix 1) |
| H03a–c | pass |
| H04 | pass |
| H05 | pass (refused at (Ī₁ − 3)/J_m = 1.01, finite at 0.99) |
| H06a–c | pass |
| H07 | pass |
| H08, T08 | pass |
| H09 | not in this slice |
| H10a, b, d | pass; H10c strict xfail (test design), post hoc pass |
| H11a, b | pass (both negative controls detect the defect) |
| T02, T04, T06, T07, T12, PS | pass |

Capability level: **L1** (material point) for MooneyRivlin, Ogden, Gent, ArrudaBoyce, FiberTension in 3-D and plane
strain. Not L2: no physical finite-strain FE exists (FE-A finite is ABSENT), so no element or patch evidence.
Experimental validation: none.
