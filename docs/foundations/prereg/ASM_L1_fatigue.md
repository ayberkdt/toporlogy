# ASM_L1 — uniaxial fatigue life and analytic Paris growth (preregistration)

Preregistered 2026-12-03 11:02 +0300 (clock), base `1e0aa9e`, branch `claude/asm-1`. Production code
`src/toporlogy/core/fatigue.py` was written before this record and only imported and checked with ruff and mypy (no
numerical evaluation). Tests: `tests/toporlogy/test_fatigue.py`, written after this record. Package reference: ASM file
10, L1 and the analytic part of L2; checks L01–L05, L07, L08 (L06 multiaxial, L09 J-integral, L10–L12 not in this
slice).

## Sources and oracle

Formulas: as stated in the package text (file 10); the original papers are not read (module docstring lists them).
Rainflow is the three-point stack rule written in the module docstring; ASTM E1049 is not read, so no ASTM claim.
**Oracle**: `aerokit.structures.fatigue` (same repository, separately written; `turn_points`, `rainflow`,
`basquin_life`, `coffin_manson_life`, `equivalent_fully_reversed`, `miner_damage`). It shares the reading of the
formulas, so agreement shows implementation consistency, not source correctness; the hand sequences and analytic
integrals below are the independent part. Paris reference: numerical integration of da/dN = C(Y Δσ √(πa))^m with
`scipy.integrate.solve_ivp` (DOP853, rtol 1e-13, atol 1e-20).

## Hand-derived rainflow results (written before the run)

| History | Turning-point indices | Counted (range, mean, count, start → end index) | Residual |
|---|---|---|---|
| A [0, 4, 1, 3, 0] | 0 1 2 3 4 | (2, 2, 1, 2→3); (4, 2, ½, 0→1); (4, 2, ½, 1→4) | [1, 4] |
| B [0, 2, 2, 2, −1, 1, 1, 0] (plateaus) | 0 1 4 5 7 | (2, 1, ½, 0→1); (3, 0.5, ½, 1→4); (2, 0, ½, 4→5); (1, 0.5, ½, 5→7) | [1, 4, 5, 7] |
| C [0, 1, 2, 1] | 0 2 3 | (2, 1, ½, 0→2); (1, 1.5, ½, 2→3) | [0, 2, 3] |
| D [3, 3, 3] | 0 | none | [0] |
| E [1, 5] | 0 1 | (4, 3, ½, 0→1) | [0, 1] |
| F [−2, 1, −3, 5, −1, 3, −4, 4, −2] | 0 … 8 | per range: 3 → ½, 4 → 1½ (½ + 1), 6 → ½, 8 → 1 (½ + ½), 9 → ½; total 4 | [3, 6, 7, 8] |

R of B: 0, −0.5, −1, 0 in the order above.

## Synthetic constants

Strain life: E = 200 GPa, σ'f = 900 MPa, b = −0.09, ε'f = 0.35, c = −0.6. Goodman Su = 1000 MPa. Paris (SI):
a₀ = 1 mm, Y = 1.12, Δσ = σmax = 100 MPa, K_c = 50 MPa√m; m = 3 with C = 1e-29, m = 4 with C = 1e-38, m = 2 with
C = 1e-22 (m/cycle, ΔK in Pa√m).

## Checks

| ID | Check | Threshold |
|---|---|---|
| L01a | Histories A–F: turning points, counted entries (range, mean, count, indices), residual as in the table | exact |
| L01b | 300 random histories (integers in [−5, 5] with plateaus, n = 2…60; and 100 float histories): Σcount = (n_tp − 1)/2; every range ≤ max − min; the range max − min is counted; x[start], x[end] reproduce range and mean; R = min/max of the two points where max ≠ 0, NaN where max = 0 (R is not bounded to [−1, 1]) | exact |
| L01c | Oracle: multiset of (range, mean, count) equals aerokit `rainflow` on the same histories; turning-point values equal aerokit `turn_points` | bitwise |
| L01d | times carried: start_time = times[start_index]; non-increasing times refused | exact |
| L02a | Basquin: σ'f(2N)^b at the returned life equals σa (grid 1e-3 σ'f … 0.99 σ'f); aerokit `basquin_life` | 1e-14 rel; 1e-13 rel |
| L02b | Strain life: curve at the returned 2N equals εa (grid εa ∈ [2.5e-4, 0.3]); aerokit `coffin_manson_life` ("no"); SWT with σmax ∈ {200, 600} MPa: SWT curve equals σmax εa, aerokit (correction "swt") | 1e-12 rel; 1e-10 rel; 1e-12 / 1e-10 rel |
| L02c | Bracket: εa = 0.5 → NaN "outside_bracket_low"; εa = 1e-4 → NaN "outside_bracket_high"; calibrated_reversals (1e2, 1e7): status "calibrated" inside, "extrapolated" outside, "uncalibrated" without | exact |
| L03 | Cycles = reversals/2 exactly; negative control: using N instead of 2N changes the amplitude by the factor 2^(−b) (|ratio − 1| > 0.05; b = −0.09 → 0.0644) | exact; > 0.05 |
| L04 | Goodman: σm = 0 → σa; σm < 0, "zero" → σa, "formula" → σa/(1 + \|σm\|/Su); σm ≥ Su refused; no compressive_mean refused (TypeError); aerokit `equivalent_fully_reversed` ("goodman", σm ≥ 0). SWT: σm = 0 → σa; σmax ≤ 0 refused; aerokit ("swt"). stress_life returns both lives; with σm = 0 they are equal | 1e-15 rel; exact; 1e-15 rel |
| L04e | Endurance: σa ≤ σe → inf, "below_endurance_limit"; without σe a life above the calibrated range is "extrapolated" (finite) | exact |
| L05 | Miner: n = (1000, 2000, 500), N = (1e4, 1e5, 2e3) → D = 0.37; any permutation gives the same D (declared limitation: no sequence effect); N = inf adds 0; negative n refused; pipeline rainflow → Basquin → Miner on a random history equals aerokit (`miner_damage` with `basquin_life` on the amplitude) | 1e-15 rel; 1e-15 rel; exact; 1e-12 rel |
| L07 | Paris: closed form vs ODE at 5 values of N up to 0.9 of the life (m = 2, 3, 4); round trip paris_cycles(a(N)) = N; m = 2 ± 1e-6 vs m = 2 (same C) | 1e-8 rel; 1e-10 rel; 1e-3 rel |
| L08 | Events: a_c = (K_c/(Yσmax))²/π, K_max(a_c) = K_c, cycles = paris_cycles(a₀, a_c), event "fracture_toughness"; a_limit < a_c → "geometry_limit"; K_max(a₀) ≥ K_c → 0 cycles; a(N) strictly increasing on a grid; m = 4 beyond the blow-up N* → inf; refusals (a₀, C, m, Y, Δσ ≤ 0, no event, a_limit ≤ a₀, a₁ < a₀, N < 0) | 1e-14 rel; exact |
| L08b | G = K²/E (plane stress), K²(1 − ν²)/E (plane strain); unit change Pa → MPa with C·(1e6)^m leaves a(N) and the Basquin life unchanged | 1e-15 rel; 1e-12 rel |

Expected (derived) value: the m = 3 life to K_c is ≈ 7.07e5 cycles (a_c = 0.06344 m); the test prints it. Not claimed:
ASTM E1049 compliance, Morrow/Walker, multiaxial or critical-plane methods, closure, thresholds, NASGRO, geometry factor
functions Y(a/W), J-integral, any calibrated material data, scatter or survival intervals.

Run: `python -m pytest tests/toporlogy/test_fatigue.py -q -s -p no:randomly -p no:cacheprovider`; log
`docs/olcumler/asm_l1_ilk_kosu.txt`.

## Result (written after the run, 2026-12-03)

Two test-design corrections were made after this record was written and **before** the first run and the commit
(`be0ce56` holds the corrected text): the L01b claim "R ∈ [−1, 1]" was false (σmin/σmax < −1 when |σmin| > σmax > 0,
> 1 when both are negative), replaced by the exact definition check; the L03 factor is 2^(−b), not 2^b. **Run 1**
(`docs/olcumler/asm_l1_ilk_kosu.txt`): 14 passed. No change to code, tests or thresholds after the run.

| ID | Measured | Threshold |
|---|---|---|
| L01a | A–E exact; F per range {3: ½, 4: 1½, 6: ½, 8: 1, 9: ½}, total 4, residual [3, 6, 7, 8] | exact |
| L01b | 0 violations in 400 histories | exact |
| L01c | 0 mismatches vs aerokit in 400 histories | bitwise |
| L01d | times carried; non-increasing times refused | exact |
| L02a | round trip 4.4e-16; aerokit 0 | 1e-14; 1e-13 |
| L02b | curve 1.6e-15, aerokit 6.6e-14; SWT curve 2.6e-15, aerokit 2.9e-14 | 1e-12; 1e-10 |
| L02c | εa = 0.2 / 3e-3 / 3e-4 → 2N = 2.63 / 1.476e4 / 1.169e13: extrapolated / calibrated / extrapolated; bracket statuses exact | exact |
| L03 | cycles = reversals/2 (bitwise); negative control 0.0644 | > 0.05 |
| L04 | Goodman formula 0, aerokit 0; SWT 0, aerokit 0; SWT at σm = 200 MPa shortens life by 0.0022–0.105 | 1e-15 |
| L04e | inf below σe; without σe: 4.43e8 reversals "extrapolated" | exact |
| L05 | D = 0.37; permutation 0; pipeline D = 1.479e-4, aerokit 2.2e-16 | 1e-15; 1e-12 |
| L07 | lives to K_c: m = 3 706 944, m = 4 6.338e7, m = 2 1.053e6 cycles (a_c = 0.063439 m); ODE 1.1e-13; round trip 4.4e-16; continuity at m = 2: 3.4e-5 | 1e-8; 1e-10; 1e-3 |
| L08 | a_c and K_c 2.2e-16; m = 4 blow-up N* = 6.439e7 (inf beyond) | 1e-14 |
| L08b | G 0 / 0; units Paris 1.1e-15, Basquin 0 | 1e-15; 1e-12 |

Reading. The life functions invert their curves to round-off and agree with the aerokit implementation (same formula
reading); the rainflow routine reproduces six hand-derived histories and the aerokit routine on 400 histories. The
predicted m = 3 life (≈ 7.07e5) was met (706 944). Level: L1 (formula and algorithm verification). Not shown: ASTM
E1049 compliance (standard not read), any material data, multiaxial or FE-history use (L06), J-integral (L09),
creep-fatigue (L3), fatigue phase field (L4). V: none.

### Correction (2026-12-03, found by the clean-worktree fast suite before ASM handoff)

`tests/toporlogy/test_fatigue.py` imported `aerokit` at module level. `aerokit` is gitignored (`.gitignore:13`,
`/src/*`), so a clean checkout failed to collect the file: the full fast suite in a clean worktree at `18605f3`
stopped with 1 collection error. The aerokit oracle is now optional:

- L01c, which is oracle-only, uses `pytest.importorskip`, with a ledger skip entry.
- The aerokit comparisons inside L02a, L02b, L04 and L05 run only when aerokit is importable. Otherwise the test
  prints "oracle not checked".
- All other checks and thresholds are unchanged.

With aerokit present the file still gives 14 passed. In the clean worktree it gives 13 passed and 1 skipped.
