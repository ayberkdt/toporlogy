# ASM_Z13 — frictionless node-to-node contact, primal–dual active set (preregistration)

Preregistered 2026-12-03 (clock in the commit), base `2c8e12b`, branch `claude/asm-1`. Package reference: ASM file 08,
Z2 ("General contact is separate: normal gap g_n ≥ 0, pressure p_n ≥ 0, p_n g_n = 0 … First implement small
deformation matching node/face contact using active set or augmented Lagrangian; avoid broad self-contact, finite
sliding and friction claims") and gate Z13 ("contact complementarity, rigid body and no penetration within registered
tolerance, friction dissipation where enabled"). This is a slice: frictionless contact, so the friction-dissipation
part of Z13 does not apply.

Production code written before this record and only imported and checked with ruff and mypy:
`src/toporlogy/fem/mesh/contact.py` (`node_pairs`, `NodePairs`, `gap_operator`, `solve_contact`, `ContactResult`,
`ContactNotConverged`). Tests are in `tests/toporlogy/test_contact.py`, written after this record.

## Method (module docstring)

**Pairs and gap.** Matching node pairs come from `split_mesh` on a flat interface, with a common normal n from the
minus side into the plus side. The gap is g = G u + g₀, with (G u)_i = n·(u⁺_i − u⁻_i). λ_i ≥ 0 is the compressive
nodal force.

**Discrete Signorini conditions.** K u − f − Gᵀλ = 0, g ≥ 0, λ ≥ 0, λ_i g_i = 0.

**Active-set iteration.** Primal–dual active set, starting with every pair active. Each solve is the saddle system
with g_A = 0 (general sparse LU, symmetric-indefinite structure), then A ← {λ − c g > 0} with c = max diag K_ff. The
iteration stops when A repeats, and raises if the set cycles or after `max_iter` solves.

**Nodal pressure.** λ_i/w_i, with tributary measure w_i = Σ ∫ N_i dA.

Not provided: friction, mortar or node-to-segment contact, non-matching meshes, finite sliding, self-contact, and
nonlinear bulk.

## Checks

E = 70 GPa, ν = 0.3. 2-D is plane strain. P₀ = 1 MPa.

| ID | Gate | Check | Threshold |
|---|---|---|---|
| ZC01 | contact patch test | Two stacked unit blocks, Q4, Q9 (4 × 4 over 1 × 2) and H8 (2 × 2 × 4), uniform pressure P₀ on the top. Symmetry rollers u_x = 0 on x = 0 (and u_y = 0 on y = 0 in 3-D), bottom u_up = 0. Every pair active; nodal pressure λ/w against P₀; displacement against the exact uniaxial field (plane strain: ε_xx = P₀ν(1 + ν)/E, ε_yy = −P₀(1 − ν²)/E; 3-D: ε_xx = ε_yy = νP₀/E, ε_zz = −P₀/E); max \|g\| / max\|u\| | all; 1e-10; 1e-10; 1e-12 |
| ZC02 | lift-off, rigid motion | Q9 blocks, top of the upper block lifted by d = 1e-4 m, bottom u_y = 0, rollers on x = 0, no load. No pair active and λ = 0. g/d − 1. The upper block moves rigidly (u_y = d, u_x = 0). The lower block has \|u\|/d | none; 1e-12; 1e-12; ≤ 1e-14 |
| ZC03 | partial contact against an independent solver | Beam [0, 2] × [0.5, 0.7] on a foundation [0, 2] × [0, 0.5], Q4 and Q9 (16 × 7), and the H8 extrusion (8 × 2 × 7 over 2 × 0.5 × 0.7). Pressure P₀ on the top for x ≤ 1 and upward traction 0.3P₀ for x ≥ 1.5; bottom fixed; the beam held against rigid sliding (and rotation about the vertical in 3-D). At least two closed and two open pairs. The active-set solution against the dual LCP solved by Lawson–Hanson NNLS (scipy) on the Schur complement S = G_f K_ff⁻¹ G_fᵀ, for λ and u. Vertical equilibrium of the beam, Σλ against the applied force. Complementarity: \|g\| on closed pairs, g on open pairs, λ on closed pairs | ≥ 2 each; 1e-8 (relative to max λ, max\|u\|); 1e-10; ≤ 1e-12 max\|u\|, ≥ 0, ≥ −1e-12 max λ |
| ZC04 | rigid-body invariance | ZC03 (Q9) with the bottom and the beam's sliding support moved by the rigid translation (1e-5, −2e-5) m. Same active set; force change; u minus the translation | same; 1e-10; 1e-10 |
| ZC05 | force transfer | ZC03 (Q9): foundation-node equilibrium K u − (contact force on the minus nodes) − reactions, relative to max λ. Force on the open pairs is exactly zero (set by construction, stated as a check of the bookkeeping) | ≤ 1e-10; = 0 |
| ZC06 | refusals | max_iter = 1 on ZC03 (needs at least two solves) raises ContactNotConverged. Wrong gap₀ shape, max_iter = 0, a wrong load length, or two Dirichlet cases raise ValueError. node_pairs with a plus node moved by 1e-3 raises ValueError | raises |

Run: `python -m pytest tests/toporlogy/test_contact.py -q -s -p no:randomly -p no:cacheprovider`,
log `docs/olcumler/asm_z13_ilk_kosu.txt`.

Not claimed: friction, a Hertz or other curved-contact benchmark (needs non-matching or curved meshes), a convergence
proof of the active-set iteration, or contact together with the cohesive law.
