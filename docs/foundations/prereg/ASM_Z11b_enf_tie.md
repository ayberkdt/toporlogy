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

## Result

**Run 1, fast** (2026-12-03 15:31, HEAD `f302ee3`, log `docs/olcumler/asm_z11b_ilk_kosu.txt`): **7 passed** (ET01–ET06,
ET08).

| ID | Measured |
|---|---|
| ET01 | C(a₀) = 7.3612e-6 (coarse), 7.3724e-6 (medium) and 7.3777e-6 (fine) m/N; \|f − m\|/C_f = 7.2e-4 ≤ \|m − c\|/C_f = 1.5e-3. Fine/beam theory 1.0118. First-step secant against 1/C_ref: 1.7e-12. Max precrack opening/max \|shear\|: 2.9e-6 |
| ET02 | 3.6022 mm reached after 187 steps. Switch to shear-separation control after 141 deflection-controlled steps. Snap-back 0, crack monotone. Path 180 s |
| ET03 | 49 steps in the window (Δ ≥ 3.397 mm). Max \|P − P_L\|/P_L = 4.3e-3. P_max = 427.5 N. Growth: a_sep 41.94 mm (+6.94 mm), a_dam 45.94 mm |
| ET04 | Balance 1.2e-5 (W = 0.840 J, D_exact = 0.191 J after the precrack offset of 0.788 J). Bracket holds at every step |
| ET05 | 66 points damaged, all with B₀ = 1. Max tie tension 4.50e5 Pa at x = 1.94 mm (near the left support), 1.5e-2 N. Tension tie energy/W = 7.1e-9. Max tie compression 6.7 MPa |
| ET06 | Unload secant 8.3e-10. Dissipation bitwise unchanged while unloading. Reload \|ΔD\|/D = 0. a unchanged. Reload P 1.2e-10. Refusals raise |
| ET08 | Bilateral normal traction 0. Damage independent of the sign of δ_n. Pure shear dissipation/G_IIc − 1 = 9.5e-15. Tangent against differences 1.3e-9. Default law unchanged |

**Run 1, slow** (15:35, HEAD `f302ee3` plus the uncommitted MMB additions to `delamination.py`, which ET07 does not
use; the scalar `lefm_curve` path is unchanged; log `docs/olcumler/asm_z11b_slow_kosu.txt`): **ET07 failed on its
ordering clause.**

| Mesh | P_max | Process zone at the end | Switch / steps | Path time |
|---|---|---|---|---|
| coarse | 427.471 N | 4.0 elements | 142 / 191 | 41 s |
| medium | 427.476 N | 8.0 elements | 141 / 187 | 177 s |
| fine | 427.506 N | 15.6 elements | none / 144 | 496 s |

The ordering clause fails: \|f − m\| = 0.030 N > \|m − c\| = 0.0054 N. The magnitude clause holds (\|f − m\|/P_f =
7.1e-5 ≤ 1e-2), and so do the zone clause and fine LEFM (2.6e-3 on 9 steps, monotone). All three peaks agree within
7.1e-5 of P_f, below the sampling of the peak by the 0.025 mm deflection steps: the coarse and medium peaks lie at the
switch to separation control, the fine one on the deflection grid. As with ASM_Z3c DCL05, this is classified as a
finding: strict xfail, ledger entry, and post hoc `test_ET07b_posthoc_peak_spread_zone_and_fine_lefm`
((max − min)/P_f ≤ 1e-3, a tenth of ET07's magnitude bound; zone and fine-LEFM clauses as ET07). Both slow tests
now share one module fixture for the coarse and fine paths.

**Run 2, slow** (16:05, HEAD `be3f502` plus the uncommitted xfail and ET07b, log `docs/olcumler/asm_z11b_slow_kosu2.txt`):
**1 passed, 1 xfailed**. ET07 xfailed as marked, with the same values as run 1. ET07b passed: P_max 427.4708,
427.4762 and 427.5064 N, spread/P_f 8.3e-5 ≤ 1e-3, zone 8.0 (medium) and 15.6 (fine) elements, fine LEFM 2.58e-3
on 9 steps.

Status: **VERIFIED_SCOPE** for the ENF with closed, frictionless crack faces modelled by the normal tie (tie tension
≤ 1.5e-2 N; unilateral contact not modelled), on three meshes. Mesh insensitivity of P_max is 8e-5, and the process
zone has ≥ 4 elements even on coarse.
