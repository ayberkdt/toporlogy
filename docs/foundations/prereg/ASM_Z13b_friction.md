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

## Result

**Run 1** (2026-12-03 16:24, HEAD `4ec4634`, log `docs/olcumler/asm_z13b_ilk_kosu.txt`): **6 passed (ZF01 Q4/Q9,
ZF02 Q4/Q9, ZF05, ZF06), 2 errors (ZF03, ZF04)**. The strip fixture raised `ContactNotConverged`: "the stick/slip
sets cycle (solve 4)" at the first pull level.

**Implementation defect, fixed** (`5611290`). With the fixed update parameter c_u the stick/slip prediction of the
strip alternated between two sets. `solve_friction` now detects a repeated status set, divides c_u by ten and restarts
from all-stick, at most three times. A disclosed diagnostic outside the repository (`fric_diag.py`) then converges at
every load and unload level in 6–8 solves. No threshold changed.

**Run 2** (16:27, HEAD `4ec4634` plus the fix, log `docs/olcumler/asm_z13b_kosu2.txt`): **6 passed, ZF03 and ZF04
failed**, both on test design:

- ZF03: `facets_where` tests every node of a facet, so the end-face selection y > TS + 1e-12 drops the lower element
  face of the strip's end (its bottom node is at y = TS). Only Q/2 is applied: Σλ_t = −6000 N/m at Q = 12000 N/m.
  With the applied load the slip zone matches bar theory (l_s = 19 mm against Q/2/(μp) = 20 mm). The sign convention
  (force on the plus node +λ_n n − λ_t t) also gives Σλ_t = −Q, not +Q as written.
- ZF04: every clause passed (0 Coulomb violations, energy identity 8.4e-16, cycle dissipation 2.0e-3 J/m, residual
  slip 4.2e-7 m) except "SLIP− during unloading". With t = (n_y, −n_x) a pull in −x on the upper body slips SLIP−
  while loading and SLIP+ while unloading (ZF02's +x slip is SLIP+), so the clause tested the wrong sign.

Both are strict xfails with ledger entries ("pre-registered check failed (test design)"). Post hoc ZF03b and ZF04b
(`591863e`, committed before their run) use a whole-pull fixture (y > TS − 1e-12: both end faces, no base facet;
applied pull checked to 1e-12) with the preregistered thresholds, Σλ_t = −Q and reverse slip = the slip status
opposite to the loading one.

**Run 3** (16:30, HEAD `591863e`, log `docs/olcumler/asm_z13b_kosu3.txt`): **8 passed, 2 xfailed**.

| ID | Measured |
|---|---|
| ZF01 | All STICK; \|u − u_unsplit\|/max\|u\| = 4.0e-15 (Q4), 2.2e-14 (Q9); max \|λ_t\|/(μλ_n) 9.2e-4; one solve |
| ZF02 | Step 2 all SLIP+ (5 Q4, 9 Q9 pairs); λ_t = μλ_n exactly; \|R_x\| = μ\|R_y\| 3.6e-14 (Q4), 9.7e-14 (Q9); closed gaps ≤ 1.7e-17 max\|u\| |
| ZF03 | xfail (test design, above). Pressure patch 2.1e-14, step 1 λ_t 2.6e-15, all STICK |
| ZF03b | Applied pull 1.000000000000 per unit Q. l_s = 9, 19, 29, 39 mm against Q/(μp) = 10, 20, 30, 40 mm (ratio 0.90, 0.95, 0.97, 0.975; the bound 0.9 Q/(μp) is checked from 0.2 μpL); contiguous at every level; \|Σλ_t + Q\|/Q ≤ 5.1e-14; slip-zone friction/Q 0.94–0.98 |
| ZF04 | xfail (test design, above) |
| ZF04b | 0 Coulomb violations, 0 slipping pairs with λ_t Δs ≤ 0, 0 sticking pairs with slip; min step dissipation 0; energy identity 1.8e-14; cycle dissipation 1.64e-2 J/m (trapezoid), 1.70e-2 J/m (backward Euler); loading slip SLIP−, SLIP+ seen on unloading; residual slip at x = 0 1.7e-6 m; Σλ_t at Q = 0 −7e-11 N/m |
| ZF05 | μ = 0 against `solve_contact`: u 7.8e-14, λ_n 2.6e-13, λ_t = 0, same active set (5 of 17 closed) |
| ZF06 | Rigid translation: forces 8.6e-11, slip increments 1.6e-11, status equal; refusals raise |

The slip zone trails bar theory by one element (h = 0.5 mm) at every level, since l_s is the last slipping node and
the shear-lag transition occupies the next element. Scope as declared under "Not claimed".
