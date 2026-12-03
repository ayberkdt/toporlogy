# ASM_D2e — GTN with nucleation and coalescence in the FE history solver (preregistration)

Preregistered before the first run, base `96c94bc`, branch `claude/asm-1` (time: the git commit time of this record).
No production code changes: `GTN` (ASM_D2, D2c) is used through the small-strain `HistoryProblem`
(`src/toporlogy/fem/mesh/history.py`), whose history-material contract it implements. Tests:
`tests/toporlogy/test_fea_gtn.py`, committed with this record before the first run, only checked with ruff. Package
reference: ASM file 06, D2 and gates D06/D11; file 15 (FE coupling). This is the first FE use of GTN; ASM_D2 and D2c
claimed none.

Model and parameters: GTN as ASM_D2c with E = 200 GPa, ν = 0.3, σ₀ = 300 MPa, H = 1 GPa, q = (1.5, 1, 2.25),
f₀ = 0.02, nucleation (f_N, ε_N, s_N) = (0.02, 0.01, 0.005), coalescence (f_c, f_F) = (0.03, 0.4)
(synthetic), local_tol = 1e-14. H8 elements, 2 × 2 × 2 Gauss points (`box`).

## Checks

| ID | Check | Threshold |
|---|---|---|
| DX01 | Homogeneous bar (H8 2 × 1 × 1, 2 × 1 × 1 m, rollers on x = y = z = 0), ε_xx = 0 → 0.03 in 30 steps (Newton tol 1e-11): σ_xx and \|σ_other\| at every Gauss point against a stress-controlled material point (lateral strain from `brentq` on σ_yy = 0, bracket [ε_t,prev − 0.002, ε_t,prev + 1e-9], rtol 1e-15); lateral strain at the corner node; porosity at every Gauss point; reaction sum at x = L against σ_xx A; the path ends above f_c | 1e-8 σ₀; 1e-10 rel; 1e-10 abs; 1e-8 rel; holds |
| DX02 | Clamped bar (H8 6 × 2 × 2, 3 × 1 × 1 m, all DOFs fixed at x = 0, u_x prescribed at x = L), nominal strain 0 → 0.02 in 20 steps (tol 1e-10): every step converges; balance of the x reactions at both ends; porosity field non-uniform (max − min > 1e-5) and within [0, f_F); at step 20 (committed state of step 19, converged displacement of step 20) the assembled tangent K δu against central differences of f_int (`linearize`, h = 1e-7 max\|u\|/max\|δu\|, random δu zero at prescribed DOFs) | converged; 1e-8 rel; holds; 1e-6 rel max\|K δu\| |

Run: `python -m pytest tests/toporlogy/test_fea_gtn.py -q -s -rfEX -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_d2e_ilk_kosu.txt`.

Not claimed: localisation, mesh objectivity or regularisation (the clamped bar is not a softening study), failure,
finite-strain FE with the options, triaxiality validation (D12), experimental validity.

## Result

The record was committed in `0060538` at 18:05:45 +0300, before the first run.

**Run 1** (HEAD `0060538`, log `docs/olcumler/asm_d2e_ilk_kosu.txt`): 1 passed (DX01), 1 failed. DX02: the first
step (nominal strain 1e-3) was rejected (`StepRejected` from a GTN cosh overflow). Diagnosis (script, not a test):
`HistoryProblem` evaluates the material first at the boundary-only displacement, 0.006 uniaxial strain in the end
layer (σ_m ≈ 1 GPa, strongly porous-plastic), and its Newton has no line search; the iterate strains grew 0.006,
0.021, 0.042, 1.9. With 200 steps (increment 1e-4) every step converged in at most 4 iterations. Finding: strict xfail
(ledger kind "pre-registered check failed", open: a line search or a Dirichlet predictor in `HistoryProblem`); post
hoc DX02b with 200 steps and the preregistered thresholds, committed in `28d0317` before its run.

**Run 2** (HEAD `28d0317`, log `docs/olcumler/asm_d2e_kosu2.txt`): **2 passed, 1 xfailed**.

| ID | Measured (run 2) |
|---|---|
| DX01 | 30 steps to ε_xx = 0.03: σ_xx and \|σ_other\| against the stress-controlled material point 9.5e-13 σ₀; lateral strain 1.1e-12; porosity 1.2e-16; end reaction against σ_xx A 3.9e-13; f at the end 0.040711 (above f_c), ε̄ 0.02764, σ_xx 301.068 MPa |
| DX02 | strict xfail (finding, run 1) |
| DX02b | 200 steps: at most 4 Newton iterations per step; reaction balance 2.1e-11; porosity at 192 Gauss points between 0.020899 and 0.041366 (160 above f_c); assembled tangent against central differences of f_int 2.3e-10 |

Scope: GTN with nucleation and coalescence works in the small-strain FE history solver on a homogeneous and a
clamped (non-homogeneous) bar with a consistent global tangent. The global Newton needs small increments here (no line
search). Localisation, regularisation, finite-strain FE with the options and failure remain open.
