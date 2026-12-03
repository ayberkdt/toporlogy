# ASM_F1 — multiplicative finite-strain J2 plasticity, Hencky elasticity (preregistration)

Preregistered 2026-12-03 11:22 +0300 (clock), base `2c558a4`, branch `claude/asm-1`. Production code
`src/toporlogy/core/finite_plasticity.py` was written before this record and only imported and checked with ruff and
mypy. Tests: `tests/toporlogy/test_finite_plasticity.py`, written after this record. Package reference: ASM file 04, F1,
checks F01–F10 (F11 homogeneous FE patch and F12 localization: not in this slice — no finite-strain history element
exists; package task FE-A).

## Source and derivation

Model as specified in the package text (Hencky energy, Mandel stress, associative flow, exponential update, zero plastic
spin). Textbooks R01–R03 (Simo–Hughes, de Souza Neto et al., Simo 1992) were **not read**. The reduction of the
return to the small-strain radial return in (εe_tr = ½ ln be_tr, τ) and the consistent tangent are derived in the module
docstring; F06 checks the reduction against the full update equations written independently in the test
(`scipy.linalg.logm` / `expm`, Mandel stress in the intermediate configuration).

## Parameters

K = 166.667 GPa, G = 76.923 GPa (E = 200 GPa, ν = 0.3), σ_y = 250 MPa, H = 1 GPa; Voce variant σ_∞ = 450 MPa, δ = 20.
Hand values: e_y = 1.25e-3, E_t = EH/(E + H) = 0.99502 GPa; uniaxial Kirchhoff stress at e11 = ln λ = 0.05:
τ11 = 298.51 MPa; residual log strain after unloading to τ11 = 0: 0.048507.

## Checks

| ID | Check | Threshold |
|---|---|---|
| F01a | Elastic (σ_y = 1e12): P = τF⁻ᵀ with τ = 2G dev(½ logm b) + K tr(½ logm b) 1 (scipy logm) for 20 random F (‖F − 1‖ ≤ 0.3) | 1e-11 rel |
| F01b | Small-strain limit: F = 1 + ε, ‖ε‖ = 1e-7: P vs PhysicalJ2 σ(ε) | 1e-5 rel |
| F01c | Elastic branch leaves Fp, p unchanged | bitwise |
| F02 | Uniaxial stress (lateral λt by Newton on P22 = 0, \|τ22\| ≤ 1e-10 σ_y), e11 = ln λ to 0.05 and back to the predicted residual: τ11 vs closed form (elastic E, plastic σ_y + E_t(e − e_y), unloading slope E); τ11 = 0 at the predicted residual strain | 1e-9 σ_y |
| F03 | Simple shear F = 1 + γ e₁⊗e₂, γ to 1 in 50 steps: det Fp − 1 and F06 residuals; τ12(γ = 1) printed | 1e-10 |
| F04 | Non-proportional random path (30 steps) with a superposed time-varying rotation Q_k: P(QF) = Q P(F), Fp and p unchanged | 1e-11 rel |
| F05 | det Fp − 1 over all histories of F03, F04, F09 (linear and Voce) | 1e-10 |
| F06 | Full residual at every step (independent formulas): ‖Fp_{n+1} − expm(Δp N) Fp_n‖ / ‖Fp_n‖, N = (3/2) dev M/q from M = 2G dev Ee + K tr Ee 1, Ee = ½ logm(FeᵀFe); \|q − κ(p)\|/σ_y at plastic steps, f ≤ 1e-9 σ_y and Δp = 0 at elastic steps; P vs Fe Ce⁻¹M Fp⁻ᵀ | 1e-10; 1e-9; 1e-10 rel |
| F07 | dP/dF vs central FD (directions random unit, h ∈ {1e-5, 1e-6, 1e-7, 1e-8}, best h) at elastic, plastic linear, plastic Voce and repeated-eigenvalue (uniaxial) states | 1e-6 rel |
| F08 | Rigid rotation F_k = R(θ_k) F₀ (θ to 2π, 64 steps): from an elastic F₀: p = 0, τ_k = R τ₀ Rᵀ; from a plastic state: \|Δp\| and ‖ΔFp‖ | 1e-11 rel; 1e-14, 1e-12 |
| F09 | D ≥ 0 at every step of F03, F04 and this path; work balance on the isochoric proportional path F = diag(λ, λ^−½, λ^−½), linear hardening, first step to the yield point ln λ = σ_y/(3G), then N equal steps in ln λ to 0.1: e(N) = \|Σ ½(P_n + P_{n+1}):ΔF − ψ_end − ΣD\| / W for N = 50, 100, 200, 400; derived first order (D_disc − D = ½H Σ Δp², nodal stresses exact on this path, work quadrature O(N⁻²)): ratios e(N)/e(2N) | D ≥ 0; ratios ∈ [1.6, 2.4] |
| F10 | Restart: 10 + 10 steps with copied state equals 20 steps; a failed update (det F < 0, NaN) raises InadmissibleState and the committed arrays are unchanged; batch of 6 equals single calls; refusals (shape, det Fp ≤ 0, p < 0) | bitwise; bitwise; 1e-12 rel; exact |

Run: `python -m pytest tests/toporlogy/test_finite_plasticity.py -q -s -p no:randomly -p no:cacheprovider`; log
`docs/olcumler/asm_f1_ilk_kosu.txt`. Not claimed: FE use, plane stress, kinematic hardening, rate/temperature (F2),
substepping, experimental validity, any comparison with a published finite-strain benchmark.
