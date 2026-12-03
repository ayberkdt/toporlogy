# ASM_Z2 — zero-thickness cohesive interface elements, small displacement (preregistration)

Preregistered 2026-12-03 13:17 +0300 (clock), base `072f357`, branch `claude/asm-1`. Production code written before
this record and only imported and checked with ruff and mypy: `src/toporlogy/fem/mesh/interface.py` (`split_mesh`,
`InterfaceElements`, `CohesiveProblem`). Interface law: `core/cohesive.py` (`CohesiveLaw`, ASM_Z1, unchanged).
Tests: `tests/toporlogy/test_interface.py`, written after this record. Package reference: ASM file 08, Z2, gates
Z07–Z09 (Z13 contact: not in this slice; only the law's frictionless compression penalty exists) and FE04, FE07,
FE16 of file 15 for the interface assembly.

## Model (module docstring)

Paired coincident faces (minus, plus) with duplicated nodes; normal from minus to plus; local frame (n, t₁, t₂);
small-displacement jump ⟦u⟧ = Σ N_a (u⁺_a − u⁻_a), δ = R⟦u⟧ = B_δ u_e; f = Σ B_δᵀ t dA, K = Σ B_δᵀ (∂t/∂δ) B_δ dA;
Gauss rule of degree 2 × face degree; 2-D uses the (n, s) block and thickness. Bulk: linear elastic `ElasticProblem`
stiffness; Newton per load step with commit/rollback of the interface state. A 3-D interface needs tear = shear
strength (no in-plane material direction). Finite rotation and surface-measure terms are not derived and not enabled.
Sources R11–R13 not read (the package text specifies the element).

## Parameters

Bulk E = 70 GPa, ν = 0.3 (plane strain in 2-D). Law (numbers only, not a material card): K = 1e15 Pa/m, N = 30 MPa,
S = 60 MPa, G_Ic = 300 J/m², G_IIc = 900 J/m², η = 2.25 (δ₀ = 3e-8 m in mode I). Blocks 1 mm × 1 mm split at
y = 0.5 mm (Q4 4 × 4; H8 2 × 2 × 2 of 1 mm³ split at z = 0.5 mm; T4 2 × 2 × 2), perturbed interior nodes where stated
(perturbation after splitting keeps the interface nodes in place).

## Checks

| ID | Gate | Check | Threshold |
|---|---|---|---|
| ZI01 | Z07 | Rigid translation and infinitesimal rigid rotation of a split body (Q4, H8, T4; perturbed): separations exactly 0, tractions 0, max \|f_int\| relative to the force of a unit-strain state | exact; exact; 1e-12 |
| ZI02 | Z07 | Uniform prescribed separation (minus block fixed, plus block translated) on a mixed-mode proportional path (θ = 30°, B = 0.25) through onset, softening, unloading, reloading and full separation (unperturbed Q4 and H8): tractions at every point vs `CohesiveLaw.update` on the same path; Σ plus reactions = A Rᵀt, Σ minus = −Σ plus; interface energy and dissipation for widths 1 mm and 2 mm (Q4) in the ratio 2 | 1e-12 rel; 1e-12 rel; 1e-12 rel |
| ZI03 | Z07 | Series patch (perturbed Q4, plane strain, elastic range): bottom u_y = 0 (u_x = 0 at one node), top u_y = U, lateral free: every interface traction t_n = σ = U/(1/K + (1 − ν²)H/E), t_s = 0; bulk σ_yy = σ, σ_xx = σ_xy = 0; top reaction σ·width | 1e-10 rel (σ_xx, σ_xy, t_s: 1e-10 σ) |
| ZI04 | Z08 | Orientation permutation: face node order reversed (2-D) / cyclically shifted and reversed (3-D), face order shuffled: same step results on the ZI02 path; 2-D (thickness 0.25 mm) vs a 3-D slab (4 × 4 × 1, depth 0.25 mm, u_z = 0 everywhere) with bottom fixed and top prescribed (u_x, u_y) into softening and separation: top reaction sums, interface energy and dissipation equal | 1e-12 rel; 1e-9 rel |
| ZI05 | Z09 | Bonded blocks vs intact: 8 × 4 Q4 (1 mm × 0.5 mm) split at y = 0.25 mm, left edge fixed, right edge u_y = 1e-6 m, linear interface (N = S = 1e10 Pa, G = 1e6 J/m²): e(K) = max nodal \|u − u_intact\|/max \|u_intact\| for K ∈ {1e16, 1e17, 1e18, 1e19} Pa/m, ratios e(K)/e(10K); condition number of the free stiffness increasing, last ratio. Negative controls: swapped normals (plus faces passed as minus faces with the minus cells' centroids, so the normal points into the side named minus; no plus-centroid check) under the ZI02 pure-opening load beyond the strength: no damage and a reaction above the correct peak; shifted face pairing refused; the same swapped input with the plus-centroid check refused | ∈ [8, 12]; increasing, last ∈ [5, 15]; as stated; raises |
| ZI06 | FE04, FE07, FE16 | Assembled K (bulk + interface) vs central FD of f_int on the free DOFs at a softening loading state (perturbed Q4 and H8, 4 random directions, best h); a step with max_iter = 1 that cannot converge raises StepRejected with u and the interface state bitwise unchanged; refusals: 3-D tear ≠ shear, a node on both sides, unequal face arrays | 1e-6 rel; bitwise; raises |

Run: `python -m pytest tests/toporlogy/test_interface.py -q -s -p no:randomly -p no:cacheprovider`, log
`docs/olcumler/asm_z2_ilk_kosu.txt`. Not claimed: contact (Z13), friction, finite sliding/rotation, DCB/ENF/MMB
(Z10–Z12), arc length or snap-back control, interface elements on curved or higher-order faces beyond what the
facet geometry provides (not tested here).
