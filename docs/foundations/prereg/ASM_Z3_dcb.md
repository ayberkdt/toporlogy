# ASM_Z3 — DCB (mode I) on the cohesive interface elements (preregistration, Z10 slice)

Preregistered 2026-12-03 13:33 +0300 (clock), base `0e03074`, branch `claude/asm-1`. Production code written before
this record and only imported and checked with ruff and mypy: `src/toporlogy/fem/mesh/delamination.py` (`DCB`,
`dcb_model`, `opening_control`, `lefm_compliance`, `lefm_curve`, `beam_theory_compliance`). It uses Z2
(`fem/mesh/interface.py`, unchanged) and the Z1 law (`core/cohesive.py`, unchanged). Tests:
`tests/toporlogy/test_dcb.py`, written after this record. Package reference: ASM file 08, Z3, gate Z10 only. ENF (Z11)
and MMB (Z12) are not in this slice: short-crack ENF snaps back and needs path following, which is not implemented.
Sources R11–R13 not read; the LEFM and beam relations used here are derived in the module docstring.

## Model (module docstring)

Two arms, each of thickness h and length L, plane strain. Interface on y = h, with the precrack 0 ≤ x < a₀ unbonded:
its nodes are duplicated but it has no interface faces and no contact. The opening Δ is prescribed at the
mid-thickness nodes of the arm ends (±Δ/2; u_x = 0 at the lower node). P is the reaction at the upper node.

Control: opening control with step halving on StepRejected, at most 10 cuts per requested opening. There is no arc
length.

LEFM reference on the same discretisation:
- C(a) from linear solves with the undamaged interface bonded for x ≥ a;
- C′(a) by central differences on a uniform crack grid;
- P_L = √(2 b G_Ic / C′), Δ_L = C P_L.

Simple beam theory, C_SBT = 8a³/(E′bh³), is used for comparison only.

## Parameters

| Item | Value |
|---|---|
| Geometry | L = 60 mm, h = 1.5 mm, a₀ = 21 mm, b = 25 mm (a₀ and every crack length below are multiples of the coarse element size 0.75 mm) |
| Bulk | E = 70 GPa, ν = 0.3, plane strain, E′ = E/(1 − ν²) |
| Law | the Z2 values (numbers only, not a material card): K = 1e15 Pa/m, N = 30 MPa, S = 60 MPa, G_Ic = 300 J/m², G_IIc = 900 J/m², η = 2.25 |
| Elements | Q9 with 3-node interface faces |
| Meshes | coarse (nx, ny_arm) = (80, 2), medium (160, 4), fine (320, 8); element size h/2, h/4, h/8 |
| Opening history | 150 steps of 0.02 mm to Δ = 3 mm; then unload in steps of 0.1 mm to 1.5 mm and reload to 3 mm (medium only) |
| LEFM crack grid | 18.0 to 37.5 mm in steps of 0.75 mm (27 points, on face boundaries of every mesh; C′ at the 25 interior points) |
| Newton | tolerance 1e-9 (relative to the internal force scale), max_iter 30 |

## Checks

| ID | Gate | Check | Threshold |
|---|---|---|---|
| DC01 | Z07, FE07 (Z2 on 3-node faces) | Perturbed Q9 4 × 4 block split at y = 0.5 mm. (a) Rigid translation and infinitesimal rotation: \|δ\|/max\|u\| and \|t\|/(K max\|u\|), residual relative to Kmax·max\|u\|. (b) Series patch as ZI03: t_n = σ = U/(1/K + (1 − ν²)H/E), t_s = 0, bulk σ_yy = σ, σ_xx = σ_xy = 0, top reaction. (c) Assembled tangent vs central FD on the free DOFs at a softening state: the ZI06b load steps 3e-8, 3e-7, 6e-7 m; 4 directions, best h | 1e-14, 1e-14, 1e-12; 1e-10 rel; 1e-6 rel and damage > 0 at the FD state |
| DC02 | Z10 compliance | C(a) at a ∈ {21, 24, 30, 36} mm on the three meshes: (a) \|C_f − C_m\| ≤ \|C_m − C_c\| at every a; (b) \|C_f − C_m\|/C_f; (c) C_f/C_SBT in a range and strictly decreasing in a (root rotation and shear make the arms more compliant than clamped Euler–Bernoulli beams, with a relative effect that decays with a/h) | as stated; ≤ 5e-3; ∈ [1.0, 1.3] |
| DC03 | Z10 load–displacement vs LEFM | Medium mesh, opening history to 3 mm. (a) Every requested opening is reached. (b) First step (elastic): P/Δ against 1/C(a₀) on the same mesh. (c) Propagation: \|P − P_L(Δ)\|/P_L(Δ) for every accepted step with Δ_L(26.25 mm) ≤ Δ ≤ 3 mm, with P_L(Δ) interpolated linearly in Δ on the LEFM curve of the medium mesh. (d) Crack growth: a_sep(3 mm) − a₀. Peak load, the LEFM load at a₀ and cut counts are recorded | reached; 1e-8 rel; ≤ 5e-2; ≥ 5 mm |
| DC04 | Z10 energy | Same path, at every accepted step: (a) \|W − (U_bulk + U_if + D)\|/W(3 mm), with W the trapezoidal external work over the prescribed DOFs and D the cumulative dissipation; (b) G_Ic·A_sep ≤ D·(1 + 1e-9) and D ≤ G_Ic·A_dam·(1 + 1e-6) (separated points dissipate G_c, partly damaged points less) | ≤ 1e-2; holds at every step |
| DC05 (slow) | Z10 mesh sensitivity | Coarse and fine paths with the same history. (a) For P_max and for P at Δ = 2.5 mm: \|f − m\| ≤ \|m − c\| and \|f − m\|/P_f. (b) Process zone at Δ = 2.5 mm, (a_dam − a_sep) divided by the element size: recorded for all three meshes and asserted on medium and fine. (c) DC03(c) on the fine mesh against its own LEFM curve | as stated, ≤ 1e-2; ≥ 3; ≤ 5e-2 |
| DC06 | Z02 at structure level, control, refusals | Medium path, continued. (a) Unloading 3 → 1.5 mm: at every step P/Δ against P(3 mm)/3 mm (frozen damage, so the response is linear); the dissipation increment, a_sep and a_dam do not change. (b) Reloading to 3 mm returns P(3 mm). (c) a_sep and a_dam are non-decreasing along the loading path. (d) Refusals (ValueError): a crack length off a face boundary; a Q4 arm with one element (no mid-thickness node); a non-uniform LEFM grid | 1e-6 rel; \|ΔD\| ≤ 1e-12 D and bitwise-equal a; 1e-6 rel; holds; raises |

Run: `python -m pytest tests/toporlogy/test_dcb.py -q -s -p no:randomly -p no:cacheprovider -m "not slow"`, log
`docs/olcumler/asm_z3_ilk_kosu.txt`. The slow DC05 runs with `--timeout=0`, log `docs/olcumler/asm_z3_slow_kosu.txt`.

Not claimed:
- ENF, MMB, snap-back control;
- comparison with a published DCB test (no source read);
- corrected beam theory, whose root-rotation constant was not derived (only the bound in DC02(c));
- geometric nonlinearity (the opening/length ratio stays below 0.06);
- orthotropic arms;
- traction-oscillation remedies such as nodal (Newton–Cotes) integration.

## Result

Commit `85be831` (prereg, code, tests) before the first run. The first runs found three implementation defects, fixed
in code, and one finding about the model that the preregistration did not anticipate. Logs: `asm_z3_ilk_kosu.txt`
(run 1), `asm_z3_kosu2.txt`, `asm_z3_kosu3.txt`, `asm_z3_kosu4.txt`, regressions `asm_z2_regresyon_z3.txt`,
`asm_z1_z2_regresyon_dissipasyon.txt`, `asm_z1_z2_regresyon_z3.txt`, slow `asm_z3_slow_kosu.txt`; diagnostics were
scratch scripts whose numbers are quoted here.

**Run 1:** 2 passed (DC01, DC02), 3 failed (DC03, DC04, DC06).

The medium path stopped at Δ = 1.38 mm (`rejected`), and the coarse mesh had a singular tangent. Diagnosis:

1. **Defect: rigid rotation not removed** (`delamination.py`). Both load nodes lie on x = 0, so a rigid rotation
   about the lower node is unconstrained. The lowest eigenvalue of K_ff was 5e-6 against 2.6e10. On the coarse
   mesh SuperLU reported "Factor is exactly singular", which escaped as RuntimeError.
   - Fix: u_y = 0 at the lower-side interface node (L, h). It lies on the symmetry plane, so its reaction is zero up
     to roundoff (measured |R|/P_max = 4.2e-11, DC04b).
2. **Defect: a singular factorisation was not a rejected step** (`interface.py`, Z2). `CohesiveProblem.step` let
   the RuntimeError escape.
   - Fix: a singular tangent or a non-finite update now raises StepRejected, as the module contract states.
   - Z2 regression after the fix: 6 passed, 2 xfailed (`asm_z2_regresyon_z3.txt`).
3. **Defect: cut budget counted cumulatively** (`opening_control`). Every rejection inside one requested opening
   counted against the budget of 10, including rejections after successful substeps, so control gave up while it was
   still making progress.
   - Fix: the budget is the halving depth (the substep never falls below the increment / 2¹⁰).

**Run 2** (rotation fix only): the same three failures, stopping at 1.38 mm.

**The finding: a limit point at Δ ≈ 1.3797 mm (medium mesh).** The diagnosis:
- Accepted substeps approached 1.37938, 1.37953, 1.37957, 1.37959 mm.
- At the 0.02 mm step, Newton 2-cycles: one quadrature point alternates between loading and unloading, with the
  residual alternating 1.26e-4 and 3.03e-3.
- From the committed state at 1.36 mm, Newton (with or without a residual-norm backtracking line search) converges
  for targets up to 1.3796 mm and stalls at about 1e-4 for 1.38, 1.39 and 1.40 mm, at any step size.

The path is post-peak (peak 86.07 N at 1.340 mm, P = 85.50 N at 1.3796 mm), right after the first quadrature point
fully separates (a_sep = 21.04 mm, a_dam = 23.21 mm). This is the signature of a limit point (local snap-back).
The preregistration expected none under opening control, and this slice has no path following. So DC03 (propagation
vs LEFM), DC05 and DC06 (unloading from 3 mm) cannot be evaluated as preregistered. They are strict xfails with ledger
entries of kind "pre-registered check failed", risk medium. Follow-up: ASM_Z3b (dissipation-controlled path
following).

**DC04 also failed for a test-design reason.** The balance used the law's per-step dissipation Y(δ_{n+1})Δd. That is
backward Euler, documented in Z1 and first order in the step. At 1.36 mm it gives 6.69e-3 J against the exact
5.83e-3 J (+15 %), and the balance error was 1.35e-2. With the exact D(κ) the error was 7.8e-5.

I first replaced the Z1 increment by the exact one. That broke Z1's preregistered discrete energy identity Z07e
(0.54 > 1e-10, `asm_z1_z2_regresyon_dissipasyon.txt`), so the change was reverted. Instead,
`CohesiveLaw.cumulative_dissipation(state)` was added: exact D(κ) for the frozen (λ₀, λ_f), additive, with Z1
unchanged. DCBPath records it as `dissipation_exact`. Z1 and Z2 after that: 15 passed, 2 xfailed
(`asm_z1_z2_regresyon_z3.txt`). DC04 is a strict xfail (test design) with post hoc DC04b.

**Run 3** (all fixes, xfails and post hoc tests): 4 passed, 3 xfailed, 1 failed. Post hoc DC06b copied DC06's
|ΔD| ≤ 1e-12 D. The dissipation is exactly 0 during unloading, but the final reload step back to Δ_r reproduces the
state only to the Newton tolerance (1e-9). κ then exceeds its committed value by roundoff at a few points:
ΔD = 3.4e-14 J = 4.8e-12 D. Test design: strict xfail, post hoc DC06c with the bound split (unloading bitwise,
reloading ≤ 1e-9 D).

**Run 4** (`asm_z3_kosu4.txt`): 5 passed, 4 xfailed (DC03, DC04, DC06, DC06b, all strict), 52.8 s.

| ID | Measured | Threshold |
|---|---|---|
| DC01 | Q9 rigid \|δ\|/max\|u\| ≤ 1.6e-16, f rel 3.3e-16; series patch t_n 3.0e-15, t_s 1.7e-15, bulk 8.7e-15, reaction 1.1e-15; tangent vs FD 4.5e-11 (damage 0.855–0.883) | 1e-14, 1e-12; 1e-10; 1e-6 |
| DC02 | C(a) for a = 21/24/30/36 mm: \|f−m\|/C_f 1.8e-3, 1.6e-3, 1.3e-3, 1.1e-3, ≤ \|m−c\|/C_f 4.3e-3 … 2.6e-3; C_f/C_SBT 1.155, 1.135, 1.107, 1.088 (decreasing) | ≤ 5e-3; ∈ [1.0, 1.3] |
| DC03b | elastic slope vs 1/C(a₀) 9.5e-12; peak 86.07 N at 1.340 mm (LEFM on the same mesh: 91.46 N at 1.203 mm); limit at 1.37959 mm | 1e-8 |
| DC04b | balance with exact D ≤ 7.6e-5 (law sum 7.96e-3 J vs exact 7.00e-3 J at the last reached opening, after unloading/reloading); bracket holds at every step; far support 4.2e-11 | 1e-2; holds; 1e-8 |
| DC06c | unloading from 1.37959 mm: secant 1.2e-10, dissipation bitwise unchanged; reload \|ΔD\|/D 4.8e-12, P 1.4e-10; a unchanged; crack monotone; refusals raise | 1e-6; bitwise; 1e-9; 1e-6 |

DC05 (slow, `asm_z3_slow_kosu.txt`, `--timeout=0`, 336.8 s, run at the state of run 4 before its xfail mark): failed, the coarse path is also rejected at a limit point (1.40 mm); the fine path was computed but the test stops at the coarse assertion. Strict xfail with a ledger entry (slow); the mark was added after this run and not re-run (slow tests are outside the fast suite).

Scope after this record: the cohesive DCB on Q9 meshes is verified up to the peak and just past it (compliance, the
elastic slope, energy with the exact dissipation, no healing). Propagation and its comparison with LEFM are not
verified here.

### Correction (after ASM_Z3b, 2026-12-03)

The Result above calls the stop at Δ ≈ 1.3797 mm (medium mesh) "the signature of a limit point (local snap-back)".
That is not supported. In the ASM_Z3b diagnostic, local separation control continued from the stop state to 3.004 mm
with Δ increasing at every step (snap-back amplitude 0). An equilibrium path with increasing Δ therefore exists.

What remains true is narrower: opening control with Newton (with or without line search, at any step size down to
the increment / 2¹⁰) finds no solution beyond about 1.3797 mm from the states it reaches. The cause, whether loss of
uniqueness of the incremental problem or path dependence of the discrete solution, is not established. The strict
xfails DC03, DC05 and DC06 keep their status, since the preregistered control fails. Their ledger reasons carry this
correction.
