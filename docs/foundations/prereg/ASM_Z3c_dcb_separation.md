# ASM_Z3c — DCB propagation past the opening-control stop with local separation control (preregistration)

Preregistered 2026-12-03 (clock in the commit), base `b8cf569`, branch `claude/asm-1`. Follows ASM_Z3 and ASM_Z3b.
Opening control stops just past the peak (medium 1.3797 mm, coarse 1.40 mm), and dissipation control (ASM_Z3b)
failed from that state. The propagation checks DC03, DC05 and DC06 of ASM_Z3 are still open.

**Disclosure.** This method was tried before this record. One medium-mesh diagnostic run of a scratch prototype
(ASM_Z3b Result: 191 steps, 3.004 mm, LEFM 2.2e-3, balance 3.0e-5) chose the method and the increment. These checks
are therefore not blind for the medium mesh. Coarse and fine (DCL05) have not been run with this method.

Production code written before this record and only imported and checked with ruff and mypy: `separation_control`,
`_separation_step`, `propagate`, and the `DCBPath.switch` and `DCBPath.control` fields in
`src/toporlogy/fem/mesh/delamination.py`. Everything else is unchanged from ASM_Z3 at `b8cf569`: specimen, law,
meshes, LEFM reference, opening history, and the opening control with its halving-depth budget. Tests are in
`tests/toporlogy/test_dcb_separation.py`, written after this record. Package reference: ASM file 08, Z3, gate Z10
("record snap-back and control strategy").

## Method (module docstring)

**Control point.** Each step prescribes the normal separation of one interface quadrature point, the *leading
point*. It is the point with the largest normal separation among those with damage < 1 in the committed state.

**Target and increment.** The target is the point's committed separation plus an increment, h = λf/20 = 2G_Ic/(20N)
= 1e-6 m (pure mode I), the same on every mesh. A failed step halves h, at most 8 times. The next step starts again
from h.

**Newton.** The unknowns are (u_free, Δ). Each iteration solves the augmented sparse system [[K_ff, K_fp m],
[b_f, b_p m]] by general LU, where m holds the Δ multipliers and b is the point's normal-separation row. A step
converges when the free residual is ≤ 1e-9 × the internal-force scale and |separation − target| ≤ 1e-9 |target|.

**Driver.** `propagate` runs opening control through the ASM_Z3 history until the first opening it cannot reach,
then separation control until Δ ≥ 3 mm.

Δ may decrease along the path. That is snap-back, and it is recorded, not hidden.

## Checks

The thresholds are those of ASM_Z3 unless stated. DCL01–DCL04 and DCL06 use the medium path. Opening control runs
first, then separation control one step at a time, with the test checking each step independently. At the end the
specimen is unloaded in 15 steps to Δ_end/2 and reloaded to Δ_end under opening control.

| ID | Gate | Check | Threshold |
|---|---|---|---|
| DCL01 | constraint | At every separation-controlled step: (a) the recorded point is the leading point, as chosen by the test from the committed state before the step; (b) the normal separation of the committed displacement at that point equals the recorded target; (c) the exact cumulative dissipation increment is ≥ 0 | all; \|sep − target\| ≤ 1e-9 \|target\|; ≥ −1e-12 D |
| DCL02 | Z10 snap-back record | Δ reaches 3 mm with no rejection; snap-back amplitude (max over steps of running max Δ − Δ) and the number of steps with ΔΔ < 0 are recorded; a_sep and a_dam are non-decreasing along the whole loading path | reached; recorded; holds |
| DCL03 | Z10 vs LEFM (= DC03(c, d)) | \|P − P_L(Δ)\|/P_L(Δ) at every accepted loading step with Δ_L(26.25 mm) ≤ Δ ≤ 3 mm; crack growth a_sep(end) − a₀ | ≤ 5e-2; ≥ 5 mm |
| DCL04 | Z10 energy (= DC04b) | \|W − (U_bulk + U_if + D_exact)\|/W(end of loading) at every step, unloading and reloading included; G_Ic A_sep ≤ D_exact (1 + 1e-9) and D_exact ≤ G_Ic A_dam (1 + 1e-6) | ≤ 1e-2; holds |
| DCL05 (slow) | Z10 mesh sensitivity (= DC05) | Coarse and fine with `propagate` and the same h: P_max and P at Δ = 2.5 mm (interpolated on the last loading pass); process zone in elements at the step nearest 2.5 mm, on medium and fine; DCL03's error on fine | \|f − m\| ≤ \|m − c\| and \|f − m\|/P_f ≤ 1e-2; zone ≥ 3; ≤ 5e-2 |
| DCL06 | Z02 at structure level (= DC06, bounds of DC06c) | Unloading from Δ_end: P/Δ against P_end/Δ_end. The law's dissipation and the exact dissipation are bitwise unchanged while unloading, and within 1e-9 D on reloading. a_sep and a_dam are bitwise unchanged. Reloading returns P_end. Refusal: increment ≤ 0 or NaN raises | 1e-6; as stated; 1e-6; raises |

Run: `python -m pytest tests/toporlogy/test_dcb_separation.py -q -s -p no:randomly -p no:cacheprovider -m "not slow"`,
log `docs/olcumler/asm_z3c_ilk_kosu.txt`. DCL05 runs with `--timeout=0`, log `docs/olcumler/asm_z3c_slow_kosu.txt`.
If DCL01–DCL04 and DCL06 pass, the ASM_Z3 xfails DC03 and DC06 remain strict xfails: their preregistered control,
opening control, does fail. Their ledger resolutions will point to the DCL results.

Not claimed: a general path-following method, ENF/MMB, a published DCB comparison, or uniqueness of the discrete
path.

## Result

Commit `2539186` (prereg, code and tests) before the first run.

**Run 1, fast** (`docs/olcumler/asm_z3c_ilk_kosu.txt`): 5 passed, 1 deselected, 95.6 s.

- DCL01: opening control took 76 steps to 1.37959 mm, followed by 191 separation-controlled steps with no halving.
  The test's own choice of leading point agreed at 191/191 steps. Max \|sep − target\|/target 1.6e-12. Min ΔD_exact
  4.1e-4 J (D = 9.115e-2 J).
- DCL02: 3.0044 mm reached after 267 steps, with no rejection. Snap-back amplitude 0, with no step of decreasing Δ.
  a_sep and a_dam are monotone. Path time 91.7 s.
- DCL03: LEFM max relative error 2.22e-3 over 128 steps (Δ ≥ 1.846 mm). Final a_sep 32.29 mm, so the growth is
  11.3 mm, and a_dam is 34.46 mm.
- DCL04: balance 2.97e-5, with no bracket violation. The law's backward-Euler sum is 0.1019 J against the exact
  0.0912 J.
- DCL06: from 3.0044 mm, unload secant 2.7e-10. Dissipation is bitwise unchanged while unloading and changes by
  3.2e-13 D on reloading. a is unchanged, and the reload P is within 2.3e-10.

These are the same numbers as the disclosed medium diagnostic, which used the same algorithm.

**Run 1, slow** (`docs/olcumler/asm_z3c_slow_kosu.txt`): DCL05 failed, 397.7 s.

| Mesh | Control | Steps | Final Δ | Snap-back | P_max | P(2.5 mm) | Process zone | Path time |
|---|---|---|---|---|---|---|---|---|
| Coarse | switch after 76 steps | 261 | 3.0113 mm | 21.4 µm | 86.1605 N | 63.4656 N | 3.0 elements | 18.8 s |
| Medium | switch after 76 steps | 267 | 3.0044 mm | — | 86.0700 N | 63.5241 N | 5.8 elements | 91.8 s |
| Fine | **opening control reached 3 mm, no switch** | 156 | 3.0000 mm | — | 86.1107 N | 63.4469 N | 11.0 elements | 272.0 s |

Fine against LEFM: 1.21e-3. P_max meets its clause: \|f − m\|/P_f 4.7e-4 ≤ \|m − c\|/P_f 1.05e-3. P(2.5 mm) does not
meet the ordering clause: \|f − m\|/P_f 1.22e-3 > \|m − c\|/P_f 9.22e-4. Both differences are within the 1e-2
magnitude bound.

The mesh-to-mesh differences, about 1e-3, are smaller than the deviation of each path from LEFM in the window (1.2e-3
fine, 2.2e-3 medium). That deviation is the sawtooth of point-by-point separation, so the ordering is not settled by
mesh convergence at this level. Per protocol, DCL05 is a strict xfail (finding) with a ledger entry. Post hoc
**DCL05b** compares the mesh-to-mesh differences with the largest LEFM deviation of the medium and fine paths.

**Finding on the ASM_Z3 stop.** The fine mesh never stops under opening control, and the coarse path does snap back,
by 21 µm. Together with the correction in ASM_Z3, this suggests the stop on coarse and medium is a property of the
discrete path at that resolution, not of the specimen. It is not established.

**Guard defect, fixed.** The guard `test_architecture::test_no_public_name_is_defined_in_two_modules` found that
`propagate` clashed with `optimization.uq.propagate`. It was renamed to `propagate_delamination` in the module and the
test, with no alias and no behaviour change. **Run 2, fast** (`docs/olcumler/asm_z3c_kosu2.txt`, after the rename): 5
passed, 2 deselected, 100.5 s, with the same numbers. **Run 2, slow** (`docs/olcumler/asm_z3c_slow_kosu2.txt`, started
before the rename on the same code, so the name differs only): DCL05 xfailed (strict) with identical numbers.
DCL05b passed (1 passed, 1 xfailed, 773.5 s). The largest mesh-to-mesh difference is 1.22e-3, against LEFM deviations of
2.22e-3 (medium) and 1.21e-3 (fine); coarse 1.41e-2 is recorded.

Status: medium-mesh propagation against LEFM, energy, constraint and unload/reload are verified under separation
control. Mesh sensitivity is verified only to the post hoc DCL05b bound.
