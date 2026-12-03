# ASM_FEA — finite-strain history FE bridge, Total Lagrangian (preregistration)

Preregistered 2026-12-03 11:40 +0300 (clock), base `9dff4d2`, branch `claude/asm-1`. Production changes written
before this record and only imported and checked with ruff and mypy: `src/toporlogy/fem/mesh/history.py`
(`HistoryProblem` accepts a model with `kinematics == "finite"` and `physical = True`; Total Lagrangian internal force
and tangent with explicit material and geometric parts; public `linearize(u, step)`; finite-mode diagnostics carry
`energy` and `dissipation` per point) and `src/toporlogy/core/finite_plasticity.py` (contract adapter
`finite_history_evaluate`: S = F⁻¹P, ℂ = dS/dE from ∂P/∂F; `FiniteJ2Hencky.evaluate`). Tests:
`tests/toporlogy/test_fea_finite_history.py`, written after this record. Package reference: ASM file 15, task FE-A,
gates FE01–FE07, FE09, FE16, FE18 (FE08 mixed u–p: not in this slice; FE10–FE15: other tasks).

## Derivation (in the module docstrings)

Weak form ∫ P : Grad δu dV₀ = δW_ext with P = F S; in Voigt form f_int = ∫ Bᵀ S dV₀ with δE = B δu, and
K = ∫ Bᵀ ℂ B dV₀ + ∫ (∇N S ∇Nᵀ) ⊗ I dV₀ (geometric). The adapter's identity: A_iJkL = ∂P_iJ/∂F_kL =
δ_ik S_LJ + F_iM ℂ_MJNL F_kN. Dead loads only. The unit-modulus finite laws (NeoHooke, SVK) stay refused by
`HistoryProblem` (existing refusal test H5 unchanged).

## Materials

F1 linear: E = 200 GPa, ν = 0.3, σ_y = 250 MPa, H = 1 GPa; F1 Voce: σ_∞ = 450 MPa, δ = 20. Mooney–Rivlin (physical,
`core/hyperelastic.py`): C10 = 0.3 MPa, C01 = 0.05 MPa, κ = 50 MPa. Meshes: `box`/`rectangle` of
`fem/mesh/mesh.py`, H8, T4 (3-D), Q4, T3 (plane strain), interior nodes perturbed with `perturb` where stated.

## Checks

| ID | Gate | Check | Threshold |
|---|---|---|---|
| A01 | FE01 | u = 0: f_int = 0 exactly; tangent equals the small-strain `HistoryProblem` tangent with `PhysicalJ2` (same K, G) on perturbed H8 and Q4 meshes (max abs difference / max abs entry) | 0; 1e-12 |
| A02 | FE01 | Rigid rotation u = (R − I)X (0.7 rad, random axis; all DOFs prescribed): max \|S\| and max nodal \|f_int\| (F1, Mooney–Rivlin; H8, T4); rotation superposed on a plastic homogeneous state: S and p unchanged | \|S\| ≤ 1e-10 σ_y (μ₀ for MR), \|f\| ≤ 1e-10 σ_y L² (μ₀L²); rel 1e-10, abs 1e-14 |
| A03 | FE02 | Homogeneous uniaxial stress (2 × 1 × 1 box, rollers on x = 0, y = 0, z = 0, prescribed u_x on x = L; unperturbed and perturbed-interior meshes), F1 linear, load to ln λ = 0.05 and unload to the predicted residual: τ11 at every point vs the closed form of ASM_F1 F02; Mooney–Rivlin to λ = 1.5: S at every point vs an independent material-point solve (lateral stretch by brentq on P22 = 0) | 1e-8 σ_y; 1e-8 rel |
| A04 | FE03 | Affine patch: perturbed Q4, T3, H8, T4 meshes, boundary nodes prescribed u = (F̄ − I)X, F̄ general with shear (‖F̄ − I‖ ≈ 0.06, three steps; F1 plastic, MR): interior nodes equal the affine field; every point's S equals the material point at F̄ | 1e-10 rel; 1e-9 rel |
| A05 | FE04 | K v vs central FD of f_int on the free DOFs (supports applied, committed plastic history, F1 Voce and MR; H8 and Q4 perturbed), 4 random v, h ∈ {1e-5, 1e-6, 1e-7, 1e-8} × L, best h | 1e-6 rel |
| A06 | FE05 | Newton with `linearize` (initial guess as `step`: previous u with the new prescribed values) on a plastic F1 step and an MR step, perturbed H8: orders q_k = log(r_{k+1}/r_k)/log(r_k/r_{k−1}) over the pairs with r_{k+1} ≥ 1e-11 r_0 (above the roundoff floor); the quadratic regime is reached if the largest q_k is ≥ 1.8 (a tangent error gives q ≈ 1 throughout); all q_k printed | max q_k ≥ 1.8 |
| A07 | FE06 | Uniaxial path of A03 (F1 linear; first step to the yield point, then N equal steps in ln λ): reaction sum on x = L equals P11·A₀; work balance e(N) = \|W_ext − Σ_q w ψ − Σ D\| / W_ext for N = 25, 50, 100, ratios e(N)/e(2N) (first order, as ASM_F1 F09) | 1e-10 rel; ∈ [1.6, 2.4] |
| A08 | FE07 | A step to det F < 0 (u_x = −1.5 L) and a large plastic step with max_iter = 1 raise StepRejected; u and the committed state bitwise unchanged, commits unchanged; the continued path equals a fresh problem without the failed attempts | bitwise |
| A09 | FE09 | Same F1 plastic patch problem in SI (m, Pa) and in (mm, N, MPa): u ratio 1e3, S ratio 1e-6, reactions equal, p equal | 1e-10 rel |
| A10 | FE16 | Refusals: plane stress 2-D (finite model), NeoHooke (unit modulus) with the existing message, small kinematics into `FiniteJ2Hencky.evaluate`, plane-stress kinematics into the adapter, a model without `kinematics` | exact (raises) |
| A11 | FE18 | Existing history FE tests unchanged and passing: `test_history_fem.py`, `test_history_physical.py`, `test_history_more_models.py`, `test_history_time_convergence.py`, `test_cyclic_plasticity.py`, `test_damage.py`, `test_creep_constraint.py`, `test_creep_temperature.py`, `test_creep_topology.py` | all pass |

Run: `python -m pytest tests/toporlogy/test_fea_finite_history.py -q -s -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_fea_ilk_kosu.txt`; A11 log `docs/olcumler/asm_fea_a11_kosu.txt`. Not claimed: mixed u–p or
near-incompressible locking behaviour (FE08), follower loads, plane stress, design sensitivities (FE10+), contact,
localization (ASM_F1 F12), mesh convergence of a non-homogeneous finite-strain problem against an external code.
