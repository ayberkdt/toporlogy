# ASM_Z3b — DCB propagation past the limit point with dissipation control (preregistration)

Preregistered 2026-12-03 14:15 +0300 (clock), base `5176339`, branch `claude/asm-1`. Follows ASM_Z3. Under opening
control the medium-mesh DCB stops at a limit point near Δ = 1.3797 mm (ASM_Z3 Result), so the propagation checks DC03,
DC05 and DC06 could not be evaluated. Production code written before this record and only imported and checked with
ruff and mypy: `dissipation_control`, `propagate` and the `DCBPath.switch` field in
`src/toporlogy/fem/mesh/delamination.py`. Everything else is unchanged from ASM_Z3 at `5176339`: specimen, law, meshes,
LEFM reference, opening history, and the opening control with its halving-depth budget. Tests:
`tests/toporlogy/test_dcb_propagation.py`, written after this record. Package reference: ASM file 08, Z3, gate Z10
("record snap-back and control strategy"). The method below is derived here; it is the same idea as the published
dissipation-based arc-length methods, which were not read.

## Method (module docstring)

**Energy identity.** The bulk is linear. The interface energy is ψ = ½(1 − d)Kλ² + ½K min(δ_n, 0)², homogeneous of
degree 2 in δ at fixed damage. So the stored energy is U = ½ uᵀ f_int = ½ Q Δ, where Q = Σ (Δ multipliers × reactions)
is the load work-conjugate to Δ (= P for the symmetric specimen).

**Constraint.** With the work increment taken as the trapezoid ½(Q₀ + Q)(Δ − Δ₀), the dissipation increment of a step
is ΔD = ½(Q₀Δ − QΔ₀). Dissipation control prescribes ΔD = τ, with Δ as an unknown.

**Newton.** Bordered Newton on (u_free, Δ): two solves with the factorised K_ff per iteration. A step converges when
the free residual is at most 1e-9 of the internal-force scale and |c| ≤ 1e-6 τ. A failed step halves τ, at most 10
times.

**Driver.** `propagate` runs opening control through the ASM_Z3 history until the first opening it cannot reach, then
switches to dissipation control until Δ ≥ 3 mm. τ = G_Ic · b · h_e / 4: about a quarter element of crack advance per
step, where h_e is the element size of the mesh.

Δ may decrease along the dissipation-controlled path; that is the snap-back, and it is recorded, not hidden.

## Checks

The thresholds are those of ASM_Z3 unless stated. DCP03–DCP06 use the medium path: `propagate`, then unload in 15
steps to Δ_end/2 and reload to Δ_end under opening control, where Δ_end is the final opening.

| ID | Gate | Check | Threshold |
|---|---|---|---|
| DCP01 | constraint | At every dissipation-controlled step, (a) ½(Q₀Δ − QΔ₀) = τ_step to the constraint tolerance; (b) the exact cumulative dissipation increment ΔD_exact (CohesiveLaw.cumulative_dissipation) is ≥ 0; max \|ΔD_exact/τ_step − 1\| recorded (the trapezoid is only the work estimate within a step) | 1e-6 τ_step; ≥ 0 (−1e-12 D tolerance) |
| DCP02 | Z10 snap-back record | Δ reaches 3 mm (no rejection); the snap-back amplitude max over steps of (running max Δ − Δ) and the number of steps with ΔΔ < 0 are recorded; a_sep and a_dam are non-decreasing along the whole path | reached; recorded; holds |
| DCP03 | Z10 vs LEFM (= DC03(c, d)) | \|P − P_L(Δ)\|/P_L(Δ) at every accepted step with Δ_L(26.25 mm) ≤ Δ ≤ 3 mm; crack growth a_sep(end) − a₀ | ≤ 5e-2; ≥ 5 mm |
| DCP04 | Z10 energy (= DC04b) | \|W − (U_bulk + U_if + D_exact)\|/W(end of loading) at every step including the unloading and reloading; G_Ic A_sep ≤ D_exact (1 + 1e-9), D_exact ≤ G_Ic A_dam (1 + 1e-6) | ≤ 1e-2; holds |
| DCP05 (slow) | Z10 mesh sensitivity (= DC05) | Coarse and fine with `propagate` and the τ of their own element size: P_max and P interpolated at Δ = 2.5 mm on the last loading pass, \|f − m\| ≤ \|m − c\|, \|f − m\|/P_f; process zone at the step nearest 2.5 mm in elements on medium and fine; DCP03 on fine | ≤ 1e-2; ≥ 3; ≤ 5e-2 |
| DCP06 | Z02 at structure level (= DC06) | Unloading from Δ_end: P/Δ against P_end/Δ_end; the law's and the exact dissipation and a_sep, a_dam unchanged; reloading returns P_end; refusals: τ ≤ 0, dissipation control from an empty path | 1e-6; \|ΔD\| ≤ 1e-12 D, bitwise a; 1e-6; raises |

Run: `python -m pytest tests/toporlogy/test_dcb_propagation.py -q -s -p no:randomly -p no:cacheprovider -m "not slow"`,
log `docs/olcumler/asm_z3b_ilk_kosu.txt`; DCP05 with `--timeout=0`, log `docs/olcumler/asm_z3b_slow_kosu.txt`.

Not claimed: a general arc-length method (this constraint needs the secant-energy identity and dissipating states, so
it applies to linear bulk with this law only), ENF/MMB, a published DCB comparison.

## Result

Commit `72c31e0` (prereg, code, tests) before the first run. **Run 1** (`docs/olcumler/asm_z3b_ilk_kosu.txt`):
5 failed, 1 deselected (DCP05 slow, not run), 45.7 s. The preregistered method does not work on this problem.

**What happened.** Two dissipation-controlled steps converged, then 11 halvings failed. The accepted steps ended at
Δ = −0.024 mm and then −3.05 mm, with the crack faces passing through each other at the precrack (no contact).
DCP01 reported a constraint error of 2e3. That number is partly a test artefact: the τ of each step was read from
`path.cuts` with an offset after the rejection. DCP02 and DCP06 failed on the rejection, DCP03 had no step in the
LEFM window, and DCP04 had a balance error of 7.6e-2.

**Diagnosis** (scratch scripts, numbers quoted):
1. Replacing the elimination through K_ff (nearly singular at the switch state, which is where opening control
   stopped) with a direct solve of the augmented sparse system gives the same outcome. The first step lands at
   Δ = −0.024 mm, P = −2.5 N, with exact dissipation 1.3 τ.
2. With step-acceptance guards (reject Δ ≤ Δ₀/2 or |ΔD_exact/τ − 1| > 0.25, then halve τ), every τ from 3.5e-4 down
   to 6.9e-7 J converges to an almost fully unloaded state, Δ ∈ [−0.045, 0.14] mm. For τ ≤ 4.4e-5 J the exact
   dissipation is 0.

Near Δ = 0 the bonded interface switches between the damaged-tension and compression branches, so the trapezoid
constraint ½(Q₀Δ − QΔ₀) = τ can be met without any damage. The constraint is ill-posed from this state: a method
failure, not a code slip. The checks are not met.

**Disposition.** `dissipation_control`, `propagate` and `DCBPath.switch` were removed from `delamination.py`, and
`test_dcb_propagation.py` was deleted. The code and tests remain at `72c31e0`, and the log is kept. No ledger
entries: the tests are gone, not xfailed.

**Diagnostic on the replacement.** Local separation control (the normal separation of the leading unseparated
quadrature point prescribed, Δ unknown) took the medium path from the opening-control stop (1.37959 mm) to 3.004 mm
in 191 steps (40 s). Δ never decreased, P matched LEFM to 2.2e-3 over the window, and the energy balance with the
exact dissipation was 3.0e-5. That method is preregistered separately as ASM_Z3c. These numbers come from the
diagnostic, not from a preregistered run.
