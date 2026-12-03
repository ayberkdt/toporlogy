# ASM_C1C2 — Chaboche cyclic plasticity and Hill48 anisotropic plasticity (preregistration)

Preregistered 2026-12-03 10:08 +0300 (clock), base `085563e`, branch `claude/asm-1`. Production code
`src/toporlogy/core/cyclic_plasticity.py` was written before this record; it was only imported and checked with
ruff and mypy (no numerical evaluation). Two edits before this record, both before any evaluation: mypy annotations,
and a bracket expansion in the Chaboche local solve for a supplied state that breaks the a-priori bound (below).
Tests: `tests/toporlogy/test_cyclic_plasticity.py`, written after this record. Package reference: ASM file 05 (C1
Chaboche, C2 Hill48; C3 Barlat is not in this slice).

## Sources and conventions

Source status: the Armstrong–Frederick backstress rule Ẋ = (2/3)C ε̇_p − γ X ṗ, the Voce law Ṙ = b(Q − R)ṗ and the
Hill (1948) quadratic form are the textbook forms named in ASM file 05; **no primary text was read in this session**
(Chaboche 1989, Lemaitre–Chaboche, Hill 1948), so no equation-by-equation agreement with them is claimed. All
derivations below are done here by hand and checked only by the tests of this record. All constants are synthetic.

Small-strain history contract (`core/constitutive.py`): `update(eps (n, 3, 3), committed, request) ->
HistoryUpdate`; physical units (Pa); tension-positive Cauchy stress; Voigt [xx, yy, zz, yz, xz, xy], engineering
shear in the strain; `evaluate` = `small_strain_history_evaluate` (3-D, plane strain embedded, plane stress refused).

### Chaboche (von Mises, m Armstrong–Frederick backstresses, Voce isotropic hardening)

ξ = dev σ − Σ X_i, q = √(3/2)‖ξ‖, f = q − σ_y − R(p), R(p) = Q(1 − e^(−bp)). Backward Euler at the end of the step,
Δε_p = Δp √(3/2) n̂ with n̂ = ξ/‖ξ‖ at t_{n+1}; X_i = a_i(X_i^n + (2/3)C_i Δε_p), a_i = 1/(1 + γ_iΔp). With the trial
deviator s* = 2G dev(ε − ε_p^n): dev σ = s* − 2GΔε_p, so ξ = s* − Σa_i X_i^n − (√6 G + √(2/3) Σa_iC_i)Δp n̂, which is
parallel to η(Δp) = s* − Σ a_i X_i^n. Hence n̂ = η/‖η‖, q = √(3/2)‖η‖ − h Δp with h = 3G + Σ a_i C_i, and Δp solves

    g(Δp) = √(3/2)‖η(Δp)‖ − h(Δp)Δp − σ_y − R(p_n + Δp) = 0,
    g'(Δp) = √(3/2) η:w/‖η‖ − h − h'Δp − R',  w = Σ γ_i a_i² X_i^n,  h' = −Σ γ_i a_i² C_i.

g(0) = f* > 0. Bracket: if √(3/2)‖X_i^n‖ ≤ C_i/γ_i (true for any state produced by this update from zero, since
√(3/2)‖X_i^{n+1}‖ ≤ a_i(C_i/γ_i + C_iΔp) = C_i/γ_i), then √(3/2)‖η‖ ≤ √(3/2)‖ξ*‖ + Σ (1 − a_i)C_i/γ_i =
√(3/2)‖ξ*‖ + Σ a_iC_iΔp, so g(Δp) ≤ f* − 3GΔp and g(f*/(3G)) ≤ 0. For a supplied state that violates the bound the
upper end is doubled until g ≤ 0 (at most 200 times). Newton steps are kept inside the bracket (bisection otherwise);
stop |g| ≤ `local_tol` σ_y (1e-12); `local_max_iter` exceeded → `ReturnMappingFailure`.

Algorithmic tangent. σ = K tr ε 1 + s* − √6 G Δp n̂. ∂g/∂ε = √(3/2) n̂ : 2G 𝕀_dev = √6 G n̂, so dΔp/dε = d =
−√6 G n̂ / g'. dη/dε = 2G 𝕀_dev + w ⊗ d; dn̂/dε = (1/‖η‖) P (2G 𝕀_dev + w ⊗ d), P = 𝕀 − n̂⊗n̂, P 𝕀_dev = 𝕀_dev − n̂⊗n̂
(n̂ deviatoric). Therefore

    ℂ = K 1⊗1 + 2G 𝕀_dev − √6 G [n̂⊗d + (Δp/‖η‖)(2G(𝕀_dev − n̂⊗n̂) + (P w)⊗d)].

The last term is not symmetric when P w ≠ 0 (backstress not parallel to the flow direction, γ_i > 0).

Energy and dissipation. ψ = ½ ε_e:ℂ_e:ε_e + Σ (3/(4C_i)) X_i:X_i + Q(p + (e^(−bp) − 1)/b); D = σ:Δε_p − Δψ_h. From the
discrete equations, X_i:Δε_p − Δψ_kin,i = (3/(4C_i))‖ΔX_i‖² + (3γ_i/(2C_i))Δp‖X_i‖² ≥ 0 and ξ:Δε_p = qΔp =
(σ_y + R(p_{n+1}))Δp, while Δψ_iso ≤ R(p_{n+1})Δp (R increasing): **D ≥ σ_y Δp**. Discrete energy identity (exact
for any elastic predictor of this form): σ_{n+1}:Δε − Δψ − D = ½ Δε_e:ℂ_e:Δε_e.

1-D reductions used as oracles (uniaxial stress σ, x = (3/2)X_11, ε_p = ε_p,11, ṗ = |ε̇_p| for one backstress, Q = 0):
yield |σ − x| = σ_y, dx = C dε_p − γ x |dε_p|. Monotonic: x = (C/γ)(1 − e^(−γε_p)). Under stress control on a loading
branch x = σ − sσ_y, so the plastic strain of a branch is the integral dε_p = dx/(C − sγx); the backward-Euler update
uses the end value x_{n+1} (σ prescribed) — the right-endpoint rectangle rule of that integral. Ratcheting per cycle
between σ_max and σ_min (σ_max − σ_min > 2σ_y, after the first reversal): x_max = σ_max − σ_y, x_min = σ_min + σ_y,

    δ = (1/γ) ln[(C² − γ² x_min²) / (C² − γ² x_max²)].

Pure shear (τ = σ_12, χ = X_12, engineering γ_p = 2ε_p,12): |τ − χ| = σ_y/√3, dχ = (C/3)dγ_p − (γ/√3)χ|dγ_p|; the
stabilized symmetric strain-controlled loop of plastic amplitude γ_pa has τ_max = σ_y/√3 + (C/(√3γ)) tanh(γγ_pa/√3),
i.e. √3 τ_max = σ_y + (C/γ) tanh(γ ε_pa) with ε_pa = γ_pa/√3 (the uniaxial formula in equivalent measures).

### Hill48 (orthotropic quadratic yield, associated flow, isotropic hardening)

q² = σ_m:𝕄:σ_m in the material frame (σ_m = Rᵀ σ R, R columns = material axes), Mandel order [11, 22, 33, √2·23,
√2·13, √2·12]: q² = F(σ22 − σ33)² + G(σ33 − σ11)² + H(σ11 − σ22)² + 2Lσ23² + 2Mσ13² + 2Nσ12². 𝕄 has a null hydrostatic
direction and must be positive definite on deviators (FG + GH + HF > 0, L, M, N > 0; checked through the eigenvalues).
F = G = H = ½, L = M = N = 3/2 gives q² = (3/2) s:s (von Mises). Associated flow Δε_p = Δp 𝕄σ/q (σ:Δε_p = qΔp; for
von Mises ‖Δε_p‖ = √(3/2)Δp, so p is the usual equivalent plastic strain). Isotropic elasticity and Δε_p deviatoric:
σ = σ* − 2GΔε_p ⇒ (I + λ𝕄)σ = σ*, λ = 2GΔp/q; in the eigenbasis of 𝕄, σ_k = σ*_k/(1 + λ μ_k), q(λ)² = Σ μ_k σ*_k²/(1 +
λμ_k)², g(λ) = q(λ) − κ(p_n + λq(λ)/(2G)) with κ(p) = σ_y + H_lin p + (σ_∞ − σ_y)(1 − e^(−δp)); g(0) = f* > 0, g → −κ < 0
as λ → ∞ (bracket doubled until g < 0); safeguarded Newton from 0.

Tangent (Mandel, material frame), derived from (I + λ𝕄)dσ + dλ 𝕄σ = ℂ_e dε and c₁ dq = c₂ dλ with dq = (𝕄σ)·dσ/q,
c₁ = 1 − κ'λ/(2G), c₂ = κ'q/(2G):

    ℂ = A ℂ_e − c₁ u (ℂ_e u)ᵀ / (c₁ m + c₂ q),  A = (I + λ𝕄)⁻¹,  u = A 𝕄σ,  m = (𝕄σ)·u,

symmetric (A commutes with the isotropic ℂ_e because 𝕄 annihilates the hydrostatic direction, and ℂ_e u = 2G u). It
is rotated to the global frame with `rotate4`. Closed-form oracles: uniaxial yield along material axis 1, 2, 3:
σ_y/√(G + H), σ_y/√(F + H), σ_y/√(F + G); in the 1–2 plane at angle θ from axis 1: σ_y/√(G c⁴ + F s⁴ + H(c² − s²)² +
2N s²c²); Lankford ratio under uniaxial stress along axis 1: r = Δε_p,22/Δε_p,33 = H/G. D = qΔp − Δψ_h ≥ σ_yΔp
(κ non-decreasing).

## Synthetic parameters

Elasticity K = 166.67e9 Pa, G = 76.92e9 Pa (steel-like). Chaboche "full": σ_y = 200 MPa, C = (60e9, 5e9) Pa, γ = (500,
50), Q = 50 MPa, b = 10. Chaboche "one AF": σ_y = 200 MPa, C = 12e9 Pa, γ = 100 (C/γ = 120 MPa). Hill: σ_y = 250 MPa,
(F, G, H, L, M, N) = (0.25, 0.35, 0.65, 1.2, 1.5, 1.8), H_lin = 1e9 Pa, σ_∞ = 300 MPa, δ = 20 (with "perfect": H_lin = 0,
no saturation). Random strain paths: increments of size 2e-3 per step (several times the yield strain 1.3e-3), seeds
from the per-test RNG reseed (crc32 of the test name).

## Checks

Relative error = max|a − b| / max|b| unless stated.

| ID | Check | Threshold |
|---|---|---|
| C01 | Linear kinematic (one backstress, γ = 0, Q = 0), uniaxial stress control 0 → σ_y + 300 MPa in 30 steps: ε_11 = σ/E + (σ − σ_y)/C on the plastic part (E = 9KG/(3K + G)) | 1e-10 rel |
| C02 | Monotonic AF ("one AF"), uniaxial stress: one elastic step to σ_y, then N uniform steps to σ_y + 0.8C/γ; final ε_p vs (1/γ)ln 5. Rectangle-rule prediction (Euler–Maclaurin, derived above): relative error e_N = 0.99415/N + 0.795/N² + O(N⁻³), overestimate | at N = 640: N·e_N ∈ [0.98, 1.01] and e_N > 0; e_320/e_640 ∈ [1.9, 2.1] |
| C02b | No backstress: Chaboche(Q, b) ≡ PhysicalJ2(saturation_stress = σ_y + Q, rate b) on a random 3-D strain path (12 steps): stress, plastic strain, p, tangent | stress/state 1e-11 rel; tangent 1e-10 rel |
| C02c | One linear kinematic backstress C ≡ PhysicalJ2 with linear isotropic hardening H = C on a proportional (radial) monotonic path ε = t E₀, random deviatoric-plus-volumetric E₀ | 1e-11 rel |
| C03 | Bauschinger (linear kinematic): after loading to σ_max = σ_y + 150 MPa, unloading to σ_max − 2σ_y + 1 MPa is elastic (ε_p unchanged, \|Δε_p\| = 0 exactly), to σ_max − 2σ_y − 1 MPa gives Δε_p,11 = −(1 MPa)/C | elastic: exact 0; plastic: 1e-9 rel |
| C04 | Stabilized symmetric pure-shear loop ("one AF"), engineering shear amplitude 0.02, 6 cycles, strain-controlled (all components prescribed, direct `update` calls), N steps per half cycle: last cycle √3 τ_max vs σ_y + (C/γ)tanh(γ ε_pa), ε_pa = (max γ_p − min γ_p)/(2√3) over the last cycle | N = 2000: ≤ 2e-3 rel; e_1000/e_2000 ∈ [1.5, 2.5] |
| C05 | Mean-stress relaxation is not claimed; instead: loop symmetry in C04, \|τ_max + τ_min\| over the last cycle | ≤ 1e-6 τ_max |
| C06 | Ratcheting ("one AF"), uniaxial stress control σ_mean = 60 MPa, σ_a = 240 MPa (x_max = 100 MPa < C/γ): path 0 → σ_max, then two full cycles; ε_p(3rd σ_max) − ε_p(2nd σ_max) vs δ = 0.01·ln(140/44) | N = 960 steps per half cycle: ≤ 2e-2 rel; e_480/e_960 ∈ [1.7, 2.3] |
| C06n | Negative control: the same path with γ = 0 (linear kinematic) ratchets \|Δε_p\| ≤ 1e-12 per cycle, the AF model ratchets > 0.5δ | as stated |
| C07 | BE equations recomputed in the test from the returned σ, ε_p, X, p ("full", random nonproportional 3-D path, 12 steps): (i) Δε_p = Δp(3/2)ξ/q; (ii) X_i(1 + γ_iΔp) = X_i^n + (2/3)C_iΔε_p; (iii) q = σ_y + R(p); (iv) σ = ℂ_e:(ε − ε_p) | (i, ii) 1e-10 rel to max‖·‖; (iii) 1e-10 σ_y; (iv) 1e-12 rel |
| C07n | Negative control: on the same nonproportional steps the trial direction ξ*/‖ξ*‖ differs from the returned flow direction by > 1e-3 in at least one plastic step (the check (i) can detect a trial-direction implementation) | > 1e-3 |
| C07r | Rotation covariance: Q ε Qᵀ with rotated committed tensors gives Q σ Qᵀ and rotated state | 1e-11 rel |
| C08 | Tangent vs central FD of the Voigt stress in the engineering Voigt strain, at plastic states of the C07 path, min over h ∈ {1e-5, …, 1e-9}; "full" (nonsymmetric) and γ = 0 | 1e-6 rel |
| C08s | γ = 0: tangent symmetric; "full" after a nonproportional step: asymmetry ‖ℂ − ℂᵀ‖/‖ℂ‖ > 1e-8 (structure claim of the derivation) | 1e-12 / > 1e-8 |
| C09 | `local_max_iter = 0` at a plastic state raises `ReturnMappingFailure`; the committed arrays are unchanged (bitwise) | exact |
| C10 | Energy: D ≥ σ_yΔp(1 − 1e-12) at every step of the C07 path and the C04 loop; identity σ:Δε − Δψ − D = ½Δε_e:ℂ_e:Δε_e | identity 1e-10 rel to max(\|σ:Δε\|, ψ_n, ψ_{n+1}) |
| C11 | FE: `HistoryProblem` 2×1×1 bar under cyclic end force (±280 MPa, 2 cycles, 16 steps) vs `drive_material_point`, end displacement, "full" Chaboche; and the same for Hill48 (unrotated, monotonic 0 → 1.1 axis-1 yield, 10 steps) | 1e-8 rel |
| C12 | Batch of 8 points vs single-point calls; plane strain `evaluate` vs the 3-D update with ε_33 = 0 (in-plane block, σ_zz in the diagnostics) | 1e-12 / 1e-14 rel |
| C13 | Units: all moduli and stresses × 1e-6 (MPa): stress × 1e-6, strains and p unchanged | 1e-12 rel |
| C14 | Refusals (ValueError): C ≤ 0, γ < 0, mismatched C/γ lengths, Q > 0 with b = 0, σ_y ≤ 0, K or G ≤ 0; Hill coefficients not 6, non-PD metric (F = G = H = −0.1; L = 0), saturation_rate without saturation_stress; plane stress `evaluate` | exact |
| H20 | Hill48(½, ½, ½, 3/2, 3/2, 3/2) ≡ PhysicalJ2 (same hardening) on a random 3-D path: stress, state, tangent | stress/state 1e-11 rel; tangent 1e-10 rel |
| H21 | Uniaxial yield, perfect plasticity, mixed control (ε_xx prescribed, other stresses 0) driven 2× past yield: plateau stress vs the closed form (a) along material axes 1, 2, 3 (load along global x with `rotation` mapping material axis k to x); (b) θ ∈ {15°, 30°, 60°} in the 1–2 plane | 1e-10 rel |
| H22 | Lankford ratio under uniaxial stress along axis 1 on the plateau: Δε_p,22/Δε_p,33 = H/G | 1e-10 rel |
| H22n | Negative controls (corrected before the run: σ_y/√(G + H) is symmetric in G and H, so a G↔H swap cannot discriminate): (a) the axis-1 yield with F and G swapped, σ_y/√(F + H), differs from the measured plateau by > 1e-2; (b) the Lankford ratio with G and H swapped, G/H, differs from the measured ratio by > 1e-2 | > 1e-2 |
| H23 | Hydrostatic invariance: adding t·1 (t = 0.05) to the strain of a plastic step leaves Δp and ε_p unchanged and shifts σ by 3Kt·1 | Δp, ε_p 1e-10 rel; σ 1e-12 rel |
| H24 | BE equations recomputed in the test (random path, rotated material): σ = ℂ_e:(ε − ε_p); Δε_p,m = Δp 𝕄σ_m/q; q(σ) = κ(p) | 1e-12 / 1e-10 rel / 1e-10 σ_y |
| H25 | Rotation: Hill48(rotation = R) on R ε_m Rᵀ equals R σ_m Rᵀ of Hill48() on ε_m (same committed state rotated) | 1e-11 rel |
| H26 | Tangent vs central FD (as C08), rotated material, hardening with saturation; symmetry | FD 1e-6 rel; ‖ℂ − ℂᵀ‖ ≤ 1e-12‖ℂ‖ |
| H27 | Energy as C10 (D ≥ σ_yΔp, identity) on the H24 path | as C10 |

Notes written before the run. C02's coefficients are computed from Euler–Maclaurin on f(x) = 1/(C − γx), x ∈ [0, 0.8C/γ]:
Σ_k f(x_{k+1})Δ − ∫f = ½Δ(f(b) − f(a)) + (Δ²/12)(f'(b) − f'(a)) + …, relative to ∫f = ln 5/γ. C04 error estimate:
backward Euler of the AF equation behaves like a modified rate γ(1 − γΔz/2); at N = 2000, Δz ≈ 1.2e-5, γΔz/2 ≈ 6e-4,
so the threshold 2e-3 has a margin of ~3. C06: rectangle-rule estimate of the error at N = 480 is ~2e-2 of δ (dominated
by the upward branch near x_max where 1/(C − γx) is largest), halving at N = 960. C04/C06 are convergence checks of
the time integration against exact continuum solutions, not checks of the closed forms against literature.

Run: `python -m pytest tests/toporlogy/test_cyclic_plasticity.py -q -p no:randomly -p no:cacheprovider`; log
`docs/olcumler/asm_c1c2_ilk_kosu.txt`. Not claimed: finite strain, rate or temperature dependence, Ohno–Wang,
multi-surface or Barlat models, kinematic hardening with Hill48, experimental validity of any parameter, FE use beyond
the uniform bar.

## Result (2026-12-03)

**Run 1** (`docs/olcumler/asm_c1c2_ilk_kosu.txt`, commit `52a9bea`): 16 passed, 10 failed.

1. Nine Hill48 tests (C12[hill], C13[hill], H20–H27): implementation error, `ValueError` from `np.einsum` in the local
   solve: the specs `"ni,i,ni->n"` in `q_of` and in g' were written for a (6,) middle operand that is (n, 6).
   Corrected to `"ni,ni,ni->n"`.
2. C11 (Chaboche bar): `StepRejected` at t = 0.75 (unloading 280 → 198 MPa). Diagnosed with a scratch script
   (iterate log): at the first global iteration the strain equals the committed one, so f* is round-off positive,
   the point is flagged plastic (Δp = 1.7e-16), and the elastoplastic tangent sends the first iterate 3e-3 past the
   elastic unload into reverse yielding; Newton then diverges on the saturating branch (deviatoric stiffness → 0) up
   to strains of 1e3. Implementation change in both models: **plastic iff f* > `local_tol`·σ_y** (the tolerance the
   local solve already accepts); the diagnostic `yield_residual` reports f* at elastic points (was min(f*, 0)).
3. With 1–2 corrected, C11 fails at t = 1.0 with residual 3.4e-8: the preregistered times t = 0.25k include the
   zero-load levels t = 1, 2, 3, 4 (applied force ~3e-8 N from sin(πt)); `HistoryProblem`'s criterion is relative to
   the applied force, so no model can converge there. **Test design error**: C11 is kept as a strict xfail (ledger
   entry in `docs/vv_kutugu.json`), with the post hoc `test_c11_posthoc_fe_bar_load_levels_away_from_zero` at t =
   0.125 + 0.25k (no zero level, peak 258.7 MPa, plastic both ways), threshold unchanged. The xfail was re-run with
   `--runxfail`: it fails with exactly that `StepRejected` at t = 1.0.

**Run 2** (`docs/olcumler/asm_c1c2_kosu2.txt`): 26 passed, 1 xfailed (C11). No threshold was changed.

| ID | Measured | Threshold |
|---|---|---|
| C01 | 2.3e-16 | 1e-10 |
| C02 | e₃₂₀ = 3.1144e-3, e₆₄₀ = 1.5553e-3, N·e₆₄₀ = 0.99538 (predicted 0.99539), ratio 2.0025 | [0.98, 1.01], [1.9, 2.1] |
| C02b | stress 5.7e-16, ε_p 1.6e-15, p 1.2e-15, tangent 1.0e-15 | 1e-11 / 1e-10 |
| C02c | stress 4.7e-16, ε_p 1.9e-16 | 1e-11 |
| C03 | elastic step bitwise; reverse increment 3.2e-14 | exact / 1e-9 |
| C04 / C05 | e₁₀₀₀ = 1.884e-4, e₂₀₀₀ = 9.42e-5, ratio 1.999; asymmetry 2.1e-11 | 2e-3, [1.5, 2.5]; 1e-6 |
| C06 / C06n | δ = 1.157453e-2; e₄₈₀ = 1.63e-2, e₉₆₀ = 8.12e-3, ratio 2.010; linear kinematic 0 | 2e-2, [1.7, 2.3]; 1e-12 |
| C07 / C07n | 36 plastic points; flow 1.8e-15, backstress 3.6e-16, yield 1.7e-13, elastic law 2.8e-16; trial-vs-end direction gap 6.1e-2 | 1e-10 / 1e-12; > 1e-3 |
| C07r | 2.3e-16 | 1e-11 |
| C08 / C08s | FD 1.5e-11 (γ > 0), 3.5e-11 (γ = 0); asymmetry 9.8e-3 (γ > 0), 4.3e-17 (γ = 0) | 1e-6; > 1e-8 / 1e-12 |
| C09 | raises, committed bitwise unchanged | exact |
| C10 | min(D − σ_yΔp) = 0 (attained at elastic steps, D = 0 exactly); identity 4.4e-16 | ≥ 0; 1e-10 |
| C11 post hoc | Chaboche 6.7e-15, Hill48 2.7e-15 | 1e-8 |
| C12 | batch 3.1e-16 (Chaboche), 2.6e-13 (Hill48); plane strain 0 | 1e-12 / 1e-14 |
| C13 | 7.0e-16, 9.8e-16 | 1e-12 |
| C14 | all refusals raised | exact |
| H20 | stress 1.7e-14, state 5.9e-14, tangent 3.7e-14 | 1e-11 / 1e-10 |
| H21 / H22 | yield 9.5e-16; r = 1.857142857143 (H/G = 13/7), error 3.6e-16 | 1e-10 |
| H22n | 5.4e-2 (F↔G swap), 0.71 (G↔H swap of r) | > 1e-2 |
| H23 | Δp 5.3e-14, ε_p 1.5e-14, stress 4.7e-16 | 1e-10 / 1e-12 |
| H24 | 33 plastic points; elastic law 8.3e-16, flow 3.5e-15, yield 9.2e-13 | 1e-12 / 1e-10 |
| H25 | 1.0e-15 | 1e-11 |
| H26 | FD 9.8e-11, asymmetry 3.6e-16 | 1e-6 / 1e-12 |
| H27 | min(D − σ_yΔp) = 0 (elastic steps); identity 1.0e-15 | ≥ 0; 1e-10 |

Reading. C02, C04 and C06 converge at first order with the predicted ratio 2; C02 matches the Euler–Maclaurin
coefficient to 1e-5, so the stress-controlled backward-Euler update is exactly the right-endpoint rectangle rule of
the AF branch integral. C07n shows the residual check (i) separates end-of-step from trial-direction flow by a factor
~1e13 on these paths. Not measured: the C10/H27 margin at plastic steps separately (the minimum over all steps is
the elastic 0). Level reached: L1 (material point) for both models, plus the uniform-bar FE comparison (L2 in the
sense of `HistoryProblem` agreeing with the material point on a uniform state; no non-uniform patch or mesh
refinement). V: none.

## Later status (2026-12-03, ASM FE-A run 1)

The C11 failure at the zero-load levels was not only a property of the preregistered times. It exposed a defect of
`HistoryProblem.step`: the convergence test was relative to the current internal force and the applied force,
which both vanish at a zero-load level, so no model could converge there. ASM FE-A run 1 (A03, a displacement-driven
unloading to the stress-free residual strain) hit the same defect. It was fixed in the implementation
(`fem/mesh/history.py`: the force scale is the largest internal force over the step's iterates). With the fix, the
original `test_c11_fe_bar_chaboche_and_hill` passes (XPASS of the strict xfail), so its xfail marker and ledger entry
were removed. Its thresholds did not change; the post hoc test stays. Record: `docs/foundations/prereg/ASM_FEA_finite_history.md`,
logs `docs/olcumler/asm_fea_ilk_kosu.txt` and `docs/olcumler/asm_fea_a11_kosu.txt`.
