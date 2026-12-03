# ASM_L2b — J-integral and interaction integral by the domain method (preregistration)

Preregistered 2026-12-03 (clock in the commit), base `2539186`, branch `claude/asm-1`. Follows ASM_L1 (L2 analytic Paris
part). Package reference: ASM file 10, L2: "Add J-integral or interaction integral FE postprocessing separately:
domain integral path independence checks under LEFM assumptions, mesh refinement, mixed-mode benchmark"; gate L09
("J-integral path/refinement").

Production code written before this record and only imported and checked with ruff and mypy:
`src/toporlogy/fem/mesh/jintegral.py` (`crack_mesh`, `plateau_weight`, `domain_integrals`, `DomainResult`,
`williams_displacement`, `williams_stress`, `effective_modulus`, `kolosov`). Tests are in
`tests/toporlogy/test_jintegral.py`, written after this record.

## Method (module docstring)

Scope: 2-D, linear elastic, small strain, isotropic for the interaction integral; a straight traction-free crack
along a mesh line, no body force, no crack-face loading.

**J.** Equivalent-domain form J = ∫_A (σ'_ij ∂u'_i/∂x'_1 − W δ_1j) ∂q/∂x'_j dA in the crack frame. The weight q is
interpolated from nodal values with the element shape functions. It is a radial plateau: 1 for r ≤ r_in, 0 for
r ≥ r_out, linear between. Integration uses the stiffness rule over the cells where q varies.

**Interaction integral.** The auxiliary field is the unit Williams leading-term field for mode I or mode II, and
K = E′ I/2.

**Williams fields.** Written from memory and **not read from a source in this session**, which is why check JI01
verifies them first. The auxiliary displacement gradient is taken by central differences, with step 1e-6 r.

**Cracked meshes.** `crack_mesh` duplicates the nodes on the crack line behind the tip for the cells above it.

## Checks

E = 1000 and ν = 0.3 unless stated. K-field problems use the square [−1, 1]² with a crack from (−1, 0) to the tip at
(0, 0). The Williams displacement is prescribed on the outer boundary, with the crack-mouth nodes at θ = ±π, and the
crack faces are free. Domains (r_in, r_out): (0.25, 0.5), (0.375, 0.625), (0.5, 0.75), (0.25, 0.875). Meshes are
Q9 n × n with n ∈ {16, 32, 64}.

| ID | Gate | Check | Threshold |
|---|---|---|---|
| JI01 | reference self-check | Exact Williams field at 200 random points (r ∈ [0.1, 1], \|θ\| ≤ 0.99π), plane strain and plane stress, (K_I, K_II) ∈ {(1, 0), (0, 1), (1, 0.5)}: (a) closed-form σ against C ε(u) with ε from central differences of u; (b) equilibrium, r \|div σ\|/max\|σ\| by differences of σ; (c) crack-face traction σ_i2 at θ = ±π relative to \|K\|/√(2πr); (d) Rice's contour J of the exact field on r = 0.5 (200-point Gauss–Legendre in θ) against (K_I² + K_II²)/E′ | 1e-6; 1e-6; 1e-12; 1e-8 |
| JI02 | L09 path independence and refinement | Mode I, plane strain, Q9 n = 16, 32, 64: J/J_exact − 1 on the four domains. On n = 64: max \|err\| and spread (max − min). For every domain, \|err\| non-increasing from 16 to 32 to 64. Observed order recorded | ≤ 1e-2; ≤ 5e-3; holds |
| JI03 | element family | T6, n = 64 (2n² triangles), mode I: max \|J/J_exact − 1\| over the domains | ≤ 1e-2 |
| JI04 | mixed-mode benchmark | Q9 n = 64, domain (0.25, 0.75), (K_I, K_II) ∈ {(1, 0), (0, 1), (1, 1), (1, −0.5)}: \|K − K*\|/\|K*\| per mode; \|J − (K_I² + K_II²)/E′\|/J with the computed K; the mode that is absent, by mesh symmetry, relative to \|K*\| | ≤ 1e-2; ≤ 2e-2; ≤ 1e-8 |
| JI05 | invariance, plane stress | The n = 32, (1, 0.5) problem rotated by 30° (mesh, boundary data and crack direction): K_I, K_II and J against the unrotated values. Plane stress, n = 64, (1, 0.5): K errors relative to \|K*\| and the J error | ≤ 1e-8; ≤ 1e-2; ≤ 1e-2 |
| JI06 | negative controls, refusals | Uncracked Q9 square with a uniform displacement gradient (including rotation): \|J\|/(σ₀² L/E). Rigid translation on the cracked mesh: J, K_I, K_II exactly 0. Rigid rotation 2e-3 on the cracked mesh: \|J\| (K recorded; it is not zero discretely, since ∫ σᵃ·∇q is only zero analytically). Refusals: r_in = r_out, zero direction, a domain with no weight gradient, a crack line with no mesh edge | ≤ 1e-10; = 0; ≤ 1e-12; raises |
| JI07 | J = G under LEFM | DCB (L = 60 mm, h = 1.5 mm per arm, a = 30 mm, E = 70 GPa, ν = 0.3, plane strain), perfectly bonded ligament, Q9 320 × 16. Prescribed opening at the arm mid-planes on x = 0, with supports as in ASM_Z3. G = P²/2 · dC/da, with dC/da by central differences over ±2 elements on the same mesh family. J on three domains, (r_in, r_out) = (2, 6), (3, 8) and (4, 12) elements. These cross the top and bottom faces, which are parallel to the crack: \|J/G − 1\| and the spread | ≤ 1e-2; ≤ 5e-3 |

Run: `python -m pytest tests/toporlogy/test_jintegral.py -q -s -p no:randomly -p no:cacheprovider`,
log `docs/olcumler/asm_l2b_ilk_kosu.txt`.

Not claimed: curved or kinked cracks, crack-face tractions, body forces, thermal strain, anisotropy, plasticity
(no K/G equivalence beyond linear elasticity), 3-D, crack growth.

## Result

Commit `8acb792` (prereg, code and tests) before the first run.

**Run 1** (`docs/olcumler/asm_l2b_ilk_kosu.txt`): 6 passed, 1 failed, 11.7 s.

- JI01: σ against C ε(u) 8.6e-11; equilibrium 1.2e-10; crack-face traction 1.2e-16; contour J 5.9e-12. The Williams
  expressions, which were written from memory, are consistent with linear elasticity, traction-free faces and
  J = (K_I² + K_II²)/E′.
- JI02: J/J_exact − 1 = 1.64e-2, 8.16e-3 and 4.07e-3 on n = 16, 32 and 64, the same on all four domains (spread
  8.0e-8 on n = 64). The observed order is 1.00, which is the expected pollution rate of the unresolved tip
  singularity for a quantity quadratic in the solution; the domain integral itself excludes the tip. The error is
  positive (J overestimated).
- JI03: T6, n = 64: 5.78e-3.
- JI04: K errors 0.9–2.1e-3. J against (K_I² + K_II²)/E′ from the computed K: at most 3.8e-6. The absent mode is
  at most 4.9e-14 of \|K*\|, by mesh symmetry.
- JI05: rotation by 30° changes K_I, K_II and J by 5.8e-13. Plane stress: K errors 1.7e-3, J error 3.8e-3.
- JI07: DCB, a = 30 mm, Q9 320 × 16: G from compliance 0.527371 J/m² (P = 108.97 N at Δ = 0.1 mm). J/G − 1 is
  −5.2e-5, −4.7e-5 and −4.2e-5 on the three domains, which cross the top and bottom faces; spread 1.0e-5.

**JI06 failed (test design).** Two of its quantities passed: the uncracked uniform field gives \|J\| = 3.2e-16 and
the rigid rotation 2.4e-19. The check also demanded *exactly* zero for a rigid translation, but Σ_n ∂N_n/∂x vanishes
only to roundoff, which left 3.1e-17. Because of the failed assertion, the refusals in JI06 did not run in run 1.

Per protocol, JI06 is a strict xfail with a ledger entry. Post hoc **JI06b** is JI06 with a translation bound of
1e-12 on the natural scale E\|u\|/√L = 1, followed by the refusals. The rigid-rotation K_II of −7.7e-7 is recorded:
∫ σᵃ·∇q vanishes only analytically.

**Run 2** (`docs/olcumler/asm_l2b_kosu2.txt`): 7 passed, 1 xfailed (JI06 strict), 13.2 s. JI06b: translation
3.1e-17, and the refusals raise.

Status: VERIFIED_SCOPE within the stated scope: 2-D, linear elastic, straight crack along a mesh line. The DCB check
(JI07) ties J to the global energy release rate of the same discretisation.
