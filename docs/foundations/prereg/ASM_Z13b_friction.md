# ASM_Z13b — 2-D node-to-node Coulomb friction, primal–dual active set with stick/slip sets (preregistration)

Preregistered 2026-12-03 (clock in the commit), base `6a96dcc`, branch `claude/asm-1`. Extends ASM_Z13 (frictionless).
Package reference: ASM file 08, Z13 ("contact complementarity, rigid body and no penetration within registered
tolerance, friction dissipation where enabled").

Production code was written before this record and only imported and checked with ruff and mypy, all in
`src/toporlogy/fem/mesh/contact.py`: `solve_friction`, `FrictionResult`, `tangent_operator`, and the status constants
`OPEN`, `STICK`, `SLIP_POS`, `SLIP_NEG`. Tests are in `tests/toporlogy/test_friction.py`, written before this record.
No friction run of any kind was made before this record.

## Method (module docstring)

- **Geometry.** 2-D matching flat interface, tangent t = (n_y, −n_x), slip s = t · (u⁺ − u⁻). The force on the plus
  node is +λ_n n − λ_t t.
- **Step conditions.** One quasi-static step from the converged u_prev, backward Euler in Δs = s − s_prev. Signorini
  as in ASM_Z13, and |λ_t| ≤ μ λ_n. Stick means Δs = 0; slip means λ_t = μ λ_n sign(Δs). Hence λ_t Δs ≥ 0 and the
  step dissipation Σ λ_t Δs ≥ 0.
- **Solver.** Primal–dual active set with sets OPEN, STICK and SLIP±. With the signs fixed, each iteration is one
  linear saddle solve: non-symmetric through the slip columns, general LU, rows and multipliers scaled by
  c = max diag K_ff.
- **Set update.** z = λ_t + c Δs and bound = μ(λ_n − c g). A pair is open if λ_n − c g ≤ 0; otherwise it sticks if
  |z| ≤ bound, else it slips with the sign of z. The iteration stops when the sets repeat and raises on a cycle.
- **Sources.** The method is written from the general idea of semismooth Newton methods for frictional contact; no
  source was read in this session. Bar theory for the shear-lag strip is derived here: friction density μp over the
  slip zone carries the pull Q, so l_s = Q/(μp) per unit thickness.

## Checks

| ID | Check | Threshold |
|---|---|---|
| ZF01 | Two blocks [0, 1] × [0, 2] split at y = 1 (Q4 and Q9 4 × 4), bottom fixed, top pressure P₀ plus shear 0.05 P₀, μ = 100. Every pair sticks; u equals the solution of the unsplit mesh (independent: plain linear solve) at every node; λ_n > 0 | all STICK; \|u − u_unsplit\|/max\|u\| ≤ 1e-10 |
| ZF02 | The same blocks, bottom fixed, top u_y = −1e-5 m, then top u_x = 1e-4 m (two steps), μ = 0.3. Step 2: every pair SLIP+, λ_n > 0, Δs > 0; λ_t = μ λ_n per pair; global \|R_x\| = μ\|R_y\| at the top; closed gaps (Q4 and Q9) | all SLIP+; ≤ 1e-12 max λ_n; ≤ 1e-10; ≤ 1e-12 max\|u\| |
| ZF03 | Strip [0, 0.1] × [1, 2] mm (ν = 0) on a fixed base, Q4 200 × 4. Pressure p = 1 MPa: λ_n/w = p (patch) with λ_t = 0 and all STICK. Then a pull Q on the left end face at Q/(μ p L) = 0.1, 0.2, 0.3, 0.4: the slip set is contiguous from x = 0, Σλ_t = Q, and for Q ≥ 0.2 μpL, 0.9 Q/(μp) ≤ l_s ≤ Q/(μp) + h (l_s = largest x of a slipping pair, h = 0.5 mm). Slip-zone friction/Q recorded | 1e-10; 1e-10; holds; 1e-10; holds |
| ZF04 | The ZF03 path, unloading through 0.3, 0.2, 0.1, 0 included, every step: Coulomb bound \|λ_t\| ≤ μλ_n (1 + 1e-12); λ_t Δs > 0 on slipping pairs; \|Δs\| ≤ 1e-12 max\|u\| on sticking pairs; step dissipation ≥ 0; energy identity W (trapezoidal, loads) = ΔU + D (trapezoidal contact work) over the path, relative to Σ\|ΔW\|; cycle dissipation > 0; reverse slip (SLIP−) during unloading; residual slip at Q = 0 | 0 violations; ≤ 1e-10; > 0; seen; > 0 |
| ZF05 | μ = 0 against `solve_contact` (ASM_Z13) on the 2-D beam-on-block of ZC03 (partial contact): u, λ_n and the active set; λ_t = 0 | ≤ 1e-12; equal; exact |
| ZF06 | ZF02 (Q4) with a rigid translation (0.3, −0.2) m added to every Dirichlet value: forces, slip increments and status unchanged. Refusals: μ < 0, a wrong-size u_prev or gap0, a 3-D problem, a 3-D tangent operator | ≤ 1e-9; equal; raise |

Run: `python -m pytest tests/toporlogy/test_friction.py -q -s -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_z13b_ilk_kosu.txt`.

Not claimed: 3-D friction, a convergence proof (Coulomb friction is non-convex), uniqueness, rate-dependent or
regularised friction, mortar or non-matching meshes, finite sliding, or friction in the cohesive interface (Z2) and
ENF crack faces.
