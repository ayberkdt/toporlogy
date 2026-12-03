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
