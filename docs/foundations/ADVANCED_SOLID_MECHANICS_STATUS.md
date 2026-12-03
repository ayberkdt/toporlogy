# Advanced solid mechanics program (ASM) — audit, status and handoff

Canonical ledger of the "Advanced Computational Solid Mechanics" execution package (19 files, dated 2026-12-02,
received 2026-12-03 as `Toporlogy_Advanced_Solid_Mechanics_Agent_Package.zip`; the package itself is not committed).
The package is a plan, not evidence: every status below is reconciled with the code at the stated SHA. Capability
levels: L0 formula/source audited, L1 material point verified, L2 element/patch verified, L3 nonlinear component with
refinement, L4 design gradients and optimization; V (experimental validation) is separate and is **none** for every
row (no licensed measured data exist in the repository).

## A0 — baseline audit (2026-12-03, base `e5daa52` = main after PR #27)

Environment: Python 3.12.1, Windows 11 (10.0.26200), numpy 2.2.6 (scipy-openblas 0.3.29), scipy 1.14.1, torch
2.5.1+cu121, 12 logical CPUs, 17.1 GB RAM of which 1.6 GB free at the audit, 284 GB disk free. `threadpoolctl` is not
installed (BLAS thread count not recorded). Optional backends at the last full suite: pardiso NOT VERIFIED, gmsh NOT
VERIFIED, cuda VERIFIED (3 tests). Last full fast suite: `db622ac` (tree of `b225b94`), 4203 passed / 87 xfailed / 5
skipped / 1 failed (SD8, test order; fixed in `f0840eb`, `2dd2711`) — `logs/fast_suite_clean_db622ac.txt`. The
package's own baseline numbers (4200 / 87 / 5 / 4 at `b225b94`) are the earlier run at `7395364`.

Method: read of the named modules plus two read-only search passes (their file:line claims were spot-checked by
reading `core/constitutive.py`, `core/viscoplastic.py`, `optimization/laminate_failure.py`,
`src/aerokit/structures/fatigue.py`). "Tests" name existing test files that exercise the code.

| Package item | Status at `e5daa52` | Evidence (path:line) | Tests |
|---|---|---|---|
| T0 kinematics F, J, C, B, E, Hencky, polar | VERIFIED_SCOPE | `core/tensor.py:596` `deformation_gradient`, `:648` `jacobian_minus_one`, `:688` `green_lagrange`, `:709` `polar_decomposition`, `:720` `hencky_strain` | test_tensor.py k1–k2, test_tensor_cofactor.py |
| T0 stress measures P, S, σ, τ | VERIFIED_SCOPE | `core/tensor.py:739–763` (`pk1_from_pk2` … `pk2_from_cauchy`) | test_tensor.py s1, s1b (work conjugacy), s1c |
| T0 contract types (Kinematics, TimeStep, MaterialRequest/Response, StateStore, HistoryUpdate) | VERIFIED_SCOPE | `core/constitutive.py:103, 144, 173, 201, 236, 770` | test_material_contract.py ct1–ct6, test_constitutive.py p3 |
| T0 finite-strain output measure | PRESENT (S and ℂ = ∂S/∂E, Voigt) | `core/constitutive.py:8–12` | — P/A (9×9) flattening ABSENT; S, ℂ suffice for symmetric S, P = F S is derived |
| T0 SPD log/exp/sqrt/power with derivatives | VERIFIED_SCOPE | `core/spectral.py:136, 156, 243` | test_spectral.py, test_spectral_second.py |
| T0 energy oracle (torch autograd) | PRESENT | `core/constitutive.py:756` `energy_oracle` | test_constitutive.py p1 |
| H1 neo-Hooke, SVK (normalized) | VERIFIED_SCOPE (unit modulus) | `core/constitutive.py:324, 363` | test_constitutive.py p1–p2 |
| H1 Mooney–Rivlin, Ogden, Gent, Arruda–Boyce, fibre term | ABSENT at `e5daa52`; added in this program, see Task status | — | — |
| H2 finite viscoelasticity | ABSENT (small-strain Prony, anisotropic and fractional only: `core/viscoelastic*.py`, `core/fractional.py`) | — | — |
| F1/F2 finite-strain plasticity | ABSENT at `e5daa52` (small-strain J2 only, `core/viscoplastic.py:98`); F1 and the F2 rate part (finite Perzyna, material point) added in this program, see Task status; F2 thermal part not attempted | — | — |
| C1 Chaboche / Armstrong–Frederick | ABSENT at `e5daa52` (isotropic hardening only); added in this program, see Task status | `core/viscoplastic.py:127` `kappa(p)` | — |
| C2 Hill48 | ABSENT at `e5daa52` (Hill only cited, `references/_composites.py:28`); added in this program, see Task status | — | — |
| Small-strain physical J2 / Perzyna / Drucker–Prager | VERIFIED_SCOPE | `core/viscoplastic.py:98, 256, 335` | test_viscoplastic.py R1–R7 |
| D1/D2 damage, crack band, GTN | ABSENT at `e5daa52` (creep damage NOT_IMPLEMENTED, `core/creep.py:59`); D1 added in this program, see Task status | — | — |
| K1a Hashin plane stress | VERIFIED_SCOPE (first-ply index = reciprocal strength ratio) | `optimization/laminate_failure.py:81` `failure_modes` | test_laminate.py l10c |
| K1a Hashin 3-D | ABSENT at `e5daa52`; BLOCKED in this program: no source with the 3-D equations was read (NASA/TM-2005-213530 Table 1, p. 4, gives only the plane-stress Hashin 1973/1980 forms) | — | — |
| K1b/K1c Puck, LaRC04/05 | ABSENT at `e5daa52`; LaRC04 (linear shear) added in this program from NASA/TM-2005-213530, see Task status; Puck and LaRC05 not attempted (sources not read) | — | — |
| K2–K4 progressive damage, laminate FE | ABSENT (explicitly excluded, `laminate_failure.py:3–5`) | — | — |
| Z1–Z3 cohesive, interface elements, contact | ABSENT at `e5daa52` (`fem/nonlinear.py:107` lists contact as not provided); Z1 law, Z2 interface elements, the Z3 DCB benchmark (with the Z3b and Z3c propagation attempts) and frictionless node-to-node contact (Z13 slice) added in this program, see Task status; friction absent | — | — |
| P1–P3 phase field | ABSENT at `e5daa52`; P1 added in this program, see Task status | — | — |
| L1 rainflow, Basquin, Coffin–Manson, Miner | ABSENT in `toporlogy` at `e5daa52`; PRESENT in the separate package `aerokit`; L1 (+ analytic L2) added in this program, see Task status | `src/aerokit/structures/fatigue.py:183, 250, 647, 718` | aerokit tests (not audited) |
| L2 Paris, K, J-integral | ABSENT at `e5daa52` (citations only, `references/_structures.py`); analytic Paris (L2 with L1) and the J-integral / interaction integral (L2b) added in this program, see Task status | — | — |
| X1/X2 crystal plasticity | ABSENT | — | — |
| M1 linear periodic homogenization | VERIFIED_SCOPE | `fem/homogenization.py:199`, `fem/mesh/homogenization.py:129` | test_homogenization.py h1–h17, test_mesh_homogenization.py |
| M2/M3 FE² | ABSENT | — | — |
| I1 identification (weighted LS, prior, SVD identifiability) | PARTIAL (Prony and Norton only; no history adjoint in identification) | `optimization/identification.py:68, 116`; `optimization/material_identification.py:262` | test_identification.py, test_material_identification.py |
| N1/N2 neural constitutive | ABSENT | — | — |
| FE-A physical small-strain history FE (general mesh) | VERIFIED_SCOPE (small strain, plane strain / 3-D) | `fem/mesh/history.py:49` `HistoryProblem` | test_history_fem.py, test_history_physical.py, test_history_more_models.py |
| FE-A physical finite-strain FE | ABSENT at `e5daa52` (`fem/nonlinear.py` is the unit-modulus route); added in this program (Total Lagrangian branch of `HistoryProblem`), see Task status | — | — |
| FE-C history adjoint / checkpoint | PRESENT for viscoelastic and Norton creep | `configuration/history_build.py`, `optimization/checkpoint.py` | test_checkpoint_adjoint.py |
| Catalog / compatibility | PRESENT | `configuration/catalog.py:46` (statuses), `:943` RESPONSE_MATRIX, `:1054` RULES | test_catalog.py, test_compatibility.py |

## Execution order chosen for this session (2026-12-03, deadline 22:00 +0300)

ASM-1 tier first, smallest independently verifiable slices, each with its preregistration committed before its first
test run (`docs/foundations/prereg/ASM_*.md`): H1 (with the applicable T0 checks), C1 + C2, D1, K1a (3-D Hashin), then
Z1, L1/L2, F1 as time allows. Not attempted in this session (with reason): C3, D2 (depend on F1; H2 and F2 were done after F1 and FE-A); K1b/K1c
(Puck and LaRC05 need the full source texts, not read: BLOCKED; LaRC04 became possible when NASA/TM-2005-213530 was obtained and read, and was done after L1); K2–K4, Z3 ENF/MMB (Z3 DCB with propagation under local separation control, Z3c), P2–P3 (P1, Z2, Z3, Z3c and the L2b J-integral were done after H2), L3–L4, X1–X2, M2–M3, I2–I3,
N1–N2 (later tiers or dependencies).

## Task status

| Task | Status | Level | Record |
|---|---|---|---|
| A0 | DONE (this file) | — | — |
| H1 | VERIFIED_SCOPE (material point; H09 not attempted) | L1 | `prereg/ASM_H1_hyperelastic.md`, `core/hyperelastic.py`, `test_hyperelastic.py` (71 passed, 1 strict xfail H10c test design) |
| C1 Chaboche, C2 Hill48 | VERIFIED_SCOPE (small strain; material point + uniform-bar FE) | L1 (+ bar) | `prereg/ASM_C1C2_cyclic_hill.md`, `core/cyclic_plasticity.py`, `test_cyclic_plasticity.py` (26 passed, 1 strict xfail C11 at the time; C11 passes since the FE-A solver fix and its xfail was removed); run 1 found an einsum bug (Hill) and a yield-tolerance robustness defect (Chaboche FE unload), both fixed in the implementation |
| D1 isotropic damage, crack band | VERIFIED_SCOPE (material point; 1-D bar localization with ν = 0); NOT unilateral, no spectral split, D08 orientation/aspect and D09 not done | L1 (+ 1-D bar) | `prereg/ASM_D1_damage.md`, `core/damage.py`, `test_damage.py` (13 passed, 1 strict xfail D04 bar test design: ν = 0.2 compatibility and first-iterate spike) |
| Z1 bilinear mixed-mode cohesive law | VERIFIED_SCOPE (interface material point; proportional paths exact, non-proportional only admissible); no interface element (Z2) | L1 | `prereg/ASM_Z1_cohesive.md`, `core/cohesive.py`, `test_cohesive.py` (9 passed); run 1 found a bitwise tangent-symmetry defect (evaluation order), fixed in the implementation |
| L1 uniaxial fatigue, L2 analytic Paris | VERIFIED_SCOPE (rainflow, Basquin, strain life, SWT, Goodman, Miner; Paris closed form with K_c / geometry events); not ASTM-labelled, no multiaxial, no J-integral | L1 | `prereg/ASM_L1_fatigue.md`, `core/fatigue.py`, `test_fatigue.py` (14 passed, run 1); oracle `aerokit.structures.fatigue` |
| K1c LaRC04, linear in-plane shear | VERIFIED_SCOPE (six Table 6 expressions with the TM's equation map; fracture-plane and kink-plane handling; three printed inconsistencies of the TM recorded); no non-linear shear, no strength ratio; literal Table 6 not transversely isotropic (#1, σ22 branch test), measured | L1 | `prereg/ASM_K1c_larc04.md`, `core/larc04.py`, `test_larc04.py` (11 passed, run 1) |
| F1 multiplicative finite J2, Hencky, exponential map | VERIFIED_SCOPE (material point; isotropic linear/Voce hardening; reduction to the small-strain return checked against the full update equations; consistent tangent); F11 (homogeneous 3-D FE patch, quadratic Newton) discharged by FE-A A03/A04/A06; F12 (localization) not done; no kinematic hardening | L1 (+ FE-A L2) | `prereg/ASM_F1_finite_j2.md`, `core/finite_plasticity.py`, `test_finite_plasticity.py` (11 passed, run 1) |
| FE-A finite-strain history FE bridge (Total Lagrangian `HistoryProblem`) | VERIFIED_SCOPE (FE01–FE07, FE09, FE16, FE18 as A01–A11: homogeneous and affine-patch agreement with the material point on Q4/T3/H8/T4, consistent tangent, quadratic Newton, reactions and work, exact rollback, units); run 1 found a convergence-criterion defect of `HistoryProblem.step` (stress-free states), fixed — it also resolves the old C11 strict xfail; no FE08 mixed u–p, no follower loads, no plane stress, no design sensitivities | L2 | `prereg/ASM_FEA_finite_history.md`, `fem/mesh/history.py`, `core/finite_plasticity.py` (`finite_history_evaluate`), `test_fea_finite_history.py` (10 passed, 1 strict xfail A03 test design) |
| F2 finite Perzyna viscoplasticity (rate part), Hencky, exponential map | VERIFIED_SCOPE (material point: rate-independent limit of order 1/m, first-order Δt convergence to the closed-form uniaxial relaxation, full residual incl. the rate equation, objectivity, consistent tangent; FE bar through FE-A); F14 temperature sweep / adiabatic heating and thermal expansion not done (no sourced temperature cards) | L1 (+ FE bar) | `prereg/ASM_F2_finite_perzyna.md`, `core/finite_plasticity.py` (`FinitePerzynaHencky`), `test_finite_perzyna.py` (8 passed, run 1) |
| H2 finite-strain Maxwell viscoelasticity, deviatoric Hencky branches | VERIFIED_SCOPE (material point: exact backward-Euler relaxation at finite stretch, first-order convergence to the exponential solution, full multiplicative flow residual, dissipation ≥ 0 and work balance, objectivity, consistent tangent, restart, WLF/Arrhenius shift at constant T; FE patch through FE-A); no volumetric relaxation, no thermoviscoelastic heat; sources R04, R19, R20 not read (model as specified in the package) | L1 (+ FE patch) | `prereg/ASM_H2_finite_maxwell.md`, `core/finite_viscoelastic.py`, `test_finite_viscoelastic.py` (9 passed, run 1) |
| P1 phase-field fracture, AT1/AT2, spectral split | VERIFIED_SCOPE (energy, residuals and tangent blocks from one potential on Q4/T3/H8/T4; second-order AT2 and AT1 profiles with the fracture energy within 0.3 % of Gc at h/ℓ = 1/4; AT1 threshold and AT2 gradual damage vs homogeneous closed forms; compression-only and residual-shear behaviour of the split documented; irreversibility as a bound with KKT residuals; staggered alternating minimisation with energy decrease and rollback); no structural benchmarks (P2), no monolithic Newton or path following, no history-field split, no vol/dev split; sources R14–R16 not read | L1 | `prereg/ASM_P1_phase_field.md`, `core/phase_field.py`, `fem/mesh/phase_field.py`, `test_phase_field.py` (7 passed, 1 strict xfail PF04 test design) |
| Z2 zero-thickness cohesive interface elements, small displacement | VERIFIED_SCOPE (mesh splitting with paired faces and coincidence/orientation checks; jump operator in a local frame on Q4/H8/T4 faces; rigid motions to roundoff; uniform mixed-mode paths equal to the Z1 law; series patch closed form; permutation and 2-D vs 3-D slab invariance; penalty convergence of order 1/K with negative controls; consistent tangent and rollback); no contact (Z13), friction, finite sliding or rotation, DCB/ENF/MMB (Z3), or path following; sources R11–R13 not read | Z1 | `prereg/ASM_Z2_interface.md`, `fem/mesh/interface.py`, `test_interface.py` (6 passed, 2 strict xfails ZI01 and ZI06 test design) |
| Z3 DCB mode I (Z10 slice) on Q9 cohesive interface elements | PARTIAL (compliance on three meshes converging, 1.1–1.8e-3 fine-medium, 9–15 % above simple beam theory and decreasing with a; elastic slope 9.5e-12; energy balance with the exact dissipation 7.6e-5; no healing on unload/reload); opening control stops just past the peak (medium 1.3797 mm, coarse 1.40 mm; not a snap-back in Δ, correction after Z3b), so propagation vs LEFM and mesh sensitivity are NOT verified (strict xfails DC03, DC05, DC06, finding); fixes from run 1: rigid rotation support, singular tangent as StepRejected (Z2), halving-depth cut budget; `CohesiveLaw.cumulative_dissipation` added (the law's step dissipation is backward Euler, +15 % on 0.02 mm steps); no ENF/MMB, no published comparison | Z2 | `prereg/ASM_Z3_dcb.md`, `fem/mesh/delamination.py`, `test_dcb.py` (5 passed, 4 strict xfails fast + DC05 slow xfail) |
| Z3b DCB propagation with dissipation control | NOT MET (method failure, run 1: from the opening-control stop state the secant-dissipation constraint ½(Q₀Δ − QΔ₀) = τ converges to nearly unloaded states, Δ = −0.024 mm first step, every τ from 3.5e-4 to 6.9e-7 J gives Δ ∈ [−0.045, 0.14] mm and zero exact dissipation for τ ≤ 4.4e-5 J; ill-posed there, not a coding slip); code and tests removed (kept at `72c31e0`); the diagnostic of local separation control reached 3 mm on medium, preregistered as Z3c | Z3 | `prereg/ASM_Z3b_dcb_propagation.md`, log `olcumler/asm_z3b_ilk_kosu.txt` (5 failed) |
| Z3c DCB propagation with local separation control | VERIFIED_SCOPE on medium (leading-point normal separation prescribed, Δ unknown; constraint 1.6e-12; 3.0044 mm with no snap-back, crack growth 11.3 mm; LEFM 2.22e-3; energy balance with the exact dissipation 3.0e-5; unload/reload secant 2.7e-10); mesh sensitivity: P_max ordered, P(2.5 mm) not ordered at the 1e-3 level of the separation sawtooth (DCL05 strict xfail, finding; post hoc DCL05b passed); the fine mesh needs no switch, coarse snaps back 21 µm; method chosen after one disclosed medium diagnostic | Z3 | `prereg/ASM_Z3c_dcb_separation.md`, `fem/mesh/delamination.py`, `test_dcb_separation.py` (5 passed fast; slow DCL05 strict xfail, DCL05b passed) |
| L2b J-integral and interaction integral (domain method), 2-D linear elastic | VERIFIED_SCOPE (straight traction-free crack along a mesh line; plateau weight; Williams auxiliary fields self-checked to 1e-10; K-field J error 4.1e-3 on Q9 64², order 1.00, path spread 8e-8; mixed-mode K within 2.1e-3; rotation invariance 6e-13; DCB J = G (compliance) within 5.2e-5); no curved cracks, crack-face loads, thermal strain, anisotropy, plasticity or 3-D | L1 (L2 analytic Paris) | `prereg/ASM_L2b_jintegral.md`, `fem/mesh/jintegral.py`, `test_jintegral.py` (7 passed, 1 strict xfail JI06 test design) |
| Z13 slice: frictionless node-to-node contact, primal–dual active set | VERIFIED_SCOPE (matching flat interface, small displacement, linear elastic bulk, 2-D and 3-D; exact multipliers; patch test pressure 5e-15; lift-off rigid to 2e-15; partial contact KKT certificate: stationarity ≤ 1e-12, \|λg\| ≤ 1e-18; rigid translation invariance 3e-13); run 1 found an unscaled saddle system (closed gaps 2.4e-5 max\|u\|), fixed; no friction, mortar, non-matching meshes or finite sliding | Z2 | `prereg/ASM_Z13_contact.md`, `fem/mesh/contact.py`, `test_contact.py` (10 passed, 3 strict xfails ZC03 test design) |
| K1a 3-D Hashin | BLOCKED (no 3-D source read; the TM gives plane stress only) | — | — |

## Current handoff

- Actual HEAD / branch / dirty state: branch `claude/asm-1` from `e5daa52`; untracked `docs/olcumler/r01.py` is
  unrelated user work and is not touched.
- Next executable task: H1 (dependency T0 present at VERIFIED_SCOPE for kinematics, measures and spectral tools).
