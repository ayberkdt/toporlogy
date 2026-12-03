# ASM_D2f — last-resort multi-start search in the GTN local solve (preregistration)

Preregistered before the first run, base `d72815d`, branch `claude/asm-1` (time: the git commit time of this record).
Production code: `GTN._chain`, `GTN._pointwise`, `GTN._search` in `src/toporlogy/core/porous_plasticity.py` and the
changed failure handling of `GTN.update` (module notes, "Last resort"). Only checked with ruff and mypy. Tests:
`tests/toporlogy/test_gtn_search.py`, committed with this record before the first run. Aim: the open finding of
ASM_D2c (DN05 nucleation_from_zero: at triaxiality 4.33 the first plastic step from f = 0 has a solution far from the
start that the primary Newton and the homotopy do not reach).

## Method (module notes)

When the batch solves (primary, fallback, homotopy) fail, every point is re-solved alone by the same chain and, if
that fails, by MINPACK hybrid steps (`scipy.optimize.root`, "hybr", analytic Jacobian) from a fixed grid of 200
starts, each end point polished by the primary Newton to `local_tol`. Exactly one distinct admissible root must be
found, otherwise `ReturnMappingFailure` (no rule for choosing between roots is assumed; uniqueness is only among the
roots the grid finds). Cases that converge today follow the same arithmetic as before (the new code runs only where
the old code raised), so their results are bitwise unchanged.

## Checks

| ID | Check | Threshold |
|---|---|---|
| DS01 | The DN05 nucleation_from_zero model (f₀ = 0, nucleation (0.02, 0.003, 0.002)) at its first plastic step on the triaxial path: `fallback_solve` = 3; Φ, normality, mass identity with nucleation and work identity recomputed in the test (as ASM_D2c DN04); the accepted root against an independent `root` call started at the root reported in the ASM_D2c run 2 diagnosis | code 3; 1e-12, 1e-9, 1e-12, 1e-12; 1e-10 rel |
| DS02 | One `update` with two points, an easy one (plastic, primary solve) and the DS01 point: stress, tangent and state of each equal to single-point updates; codes 0 and 3 | bitwise; exact |
| DS03 | Regression and the D2c finding: `test_gtn.py`, `test_finite_gtn.py`, `test_gtn_nucleation_coalescence.py` (with the strict xfail of DN05 nucleation_from_zero removed in this commit and its ledger entry deleted: the case is expected to pass), `test_finite_gtn_nucleation_coalescence.py`, `test_fea_gtn.py` | all pass; the other strict xfails unchanged, except DF07b below |

DF07b (ASM_D2b, strict xfail, test design: the reference `brentq` bracket asks the GTN material point for a 5 %
lateral strain jump, where the local solve failed): if the search now solves that reference, DF07b passes and its
strict xfail reports a failure (XPASS); that outcome would be recorded and the marker removed in a later commit, not
counted as a failure of this record. Any other change of an existing result counts as a failure of DS03.

Run: `python -m pytest tests/toporlogy/test_gtn_search.py tests/toporlogy/test_gtn.py tests/toporlogy/test_finite_gtn.py
tests/toporlogy/test_gtn_nucleation_coalescence.py tests/toporlogy/test_finite_gtn_nucleation_coalescence.py
tests/toporlogy/test_fea_gtn.py -q -s -rfEX -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_d2f_ilk_kosu.txt`.

Not claimed: that the grid finds every root or that the accepted root is the physically right branch when the local
problem is unstable (it is the only one found); robustness for every large increment; cost (the search is slow and
meant only for rare points).
