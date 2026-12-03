# ASM_Z11b — ENF (mode II) with a linear normal tie on the cohesive interface (preregistration)

Preregistered 2026-12-03 (clock in the commit), base `5953b00` (ASM_Z11 preregistration, whose run 1 failed:
`ASM_Z11_enf.md` Result). Branch `claude/asm-1`.

## What changed after ASM_Z11 run 1, and what was run before this record

- `CohesiveLaw(normal_tie=False)` is a new opt-in. With `True`, the normal direction is a linear frictionless tie:
  t_n = K δ_n in tension and compression, undamaged, energy ½Kδ_n², tangent K. δ_n is left out of λ and B, so
  λ = √(δ_s² + δ_t²), B = 1, and damage is driven by shear alone. The default law is unchanged.
- The ENF model functions are unchanged from `5953b00` (`enf_model`, `enf_compliance`, `enf_beam_compliance`, the
  `component` argument, `dissipation_offset`). Only their docstring gained the Z11 run 1 note. The precrack points
  still start fully damaged. With the tie they carry the linear normal tie and no shear.
- The LEFM reference `enf_compliance` is the same: at zero separation, the tangent of a fully damaged point is K
  normal and 0 shear, with or without the tie.
- **Disclosed diagnostic, the only ENF run with the tie before this record.** Coarse mesh, opening control through
  the first 40 deflection steps (to 1.0 mm). Rejected None, every step in one Newton iteration, P = 134.9 N at
  1.0 mm, a_dam = 35.5 mm, max tie tension 1.84e5 Pa. Script and output in the session scratchpad, not in the
  repository. Nothing about the medium path, the LEFM comparison or the energy was looked at.

Tests: `tests/toporlogy/test_enf_tie.py`. These are the ASM_Z11 tests with the law switched to `normal_tie=True` and
the IDs renamed EN → ET. ET05 is replaced, because B = 1 by construction under the tie (EN05's B ≥ 0.9 would be
empty), and ET08 is new. Every other threshold is unchanged from ASM_Z11.

## Method

The same as ASM_Z11: specimen, precrack state, LEFM reference on the same discretisation with closed faces, simple
beam theory for comparison, deflection control with shear-separation control as fallback, D_MAX = 3.6 mm.

The tie models crack faces that stay closed, which is the idealisation the LEFM reference already makes. It is valid
only while the tie tension is negligible. Unilateral frictionless contact would open there, and with this tie it
cannot. ET05 checks this.

## Checks

| ID | Check | Threshold |
|---|---|---|
| ET01 | as EN01 (compliance convergence, fine/beam ratio, first-step secant vs 1/C_ref, precrack opening ratio recorded) | ≤ 1e-2; ∈ [1, 1.3]; 1e-6 |
| ET02 | as EN02 (3.6 mm reached, control record, a_sep and a_dam monotone) | as EN02 |
| ET03 | as EN03 (LEFM in the window a ≥ 38 mm, growth) | monotone; ≤ 5e-2; ≥ 5 mm |
| ET04 | as EN04 (balance with the exact dissipation minus the precrack offset; G_Ic/G_IIc bracket) | ≤ 1e-2; holds |
| ET05 | Tie validity at the final state (= end of loading, asserted): max tensile tie traction / N. Tension tie energy Σ ½t₊²/K dA over W(end of loading). Onset mode mix of every point damaged during the run exactly 1. Location of the max tension and max compression recorded | ≤ 5e-2; ≤ 1e-6; = 1 |
| ET06 | as EN06 (unload secant, dissipation bitwise while unloading, reload, a unchanged, refusals) | as EN06 |
| ET07 (slow) | as EN07 (P_max ordering ≤ 1e-2, zone ≥ 3 elements on medium and fine, fine LEFM) | as EN07 |
| ET08 | Material point of the tie law. Normal traction = Kδ_n for ±δ_n (undamaged and damaged). Damage and B₀ = 1 independent of the sign of δ_n. A pure shear path to 1.2 λ_f with alternating δ_n = ±1e-9 m dissipates G_IIc (exact cumulative dissipation). Consistent tangent against central differences (h = 1e-12 m) at a softening state with all three components. The default law keeps its unilateral closure (K δ_n in compression and tension before onset) | 1e-15; holds; 1e-12; 1e-6; 1e-15 |

Run: `python -m pytest tests/toporlogy/test_enf_tie.py -q -s -p no:randomly -p no:cacheprovider -m "not slow"`, log
`docs/olcumler/asm_z11b_ilk_kosu.txt`. ET07 runs with `--timeout=0`, log `docs/olcumler/asm_z11b_slow_kosu.txt`.

Not claimed: unilateral contact of the crack faces (Z13 is node-to-node and not coupled to the cohesive interface),
friction, MMB, large deflection, or a published ENF comparison.
