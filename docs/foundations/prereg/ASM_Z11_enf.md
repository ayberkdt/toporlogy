# ASM_Z11 — end-notched flexure (ENF, mode II) on the cohesive interface elements (preregistration)

Preregistered 2026-12-03 (clock in the commit), base `c761971`, branch `claude/asm-1`. Follows ASM_Z3, Z3c and Z13.
Package reference: ASM file 08, Z3, benchmark Z11 ("ENF (mode II): benchmark geometry, beam/LEFM assumptions,
compliance and fracture toughness, load-displacement curve, crack length and energy release rate … at least 3 mesh
levels … several elements in cohesive process zone … Record snap-back and control strategy").

Production code written before this record and only imported and checked with ruff and mypy, all in
`src/toporlogy/fem/mesh/delamination.py`:

- `enf_model`, `enf_compliance` and `enf_beam_compliance`.
- `DCBModel.dissipation_offset`, subtracted in the recorded exact dissipation.
- The recorded load is now sign(m₀) × reaction. For the DCB, m₀ = ½ > 0, so nothing changes.
- `separation_control` and `propagate_delamination` take `component` (default 0, the ASM_Z3c behaviour, unchanged);
  1 prescribes the shear separation of the point with the largest \|δ_s\|, in its current sign.

Tests are in `tests/toporlogy/test_enf.py`, written after this record. No ENF run of any kind was made before this
record.

## Method (module docstring)

**Specimen.** The same two-arm specimen as ASM_Z3: h = 1.5 mm per arm, b = 25 mm, E = 70 GPa, ν = 0.3, plane strain.
The span is 2L = 100 mm between supports at the lower corners (u_y = 0). The load is u_y = −Δ at the top mid-span node,
with u_x = 0 there. Precrack a₀ = 35 mm (a₀/L = 0.7, near the beam-theory stability limit a/L ≈ 0.69 under deflection
control). Law as ASM_Z3: G_IIc = 900 J/m², S = 60 MPa, K = 1e15 Pa/m.

**Precrack.** The interface covers every face, and the precrack quadrature points (x < a₀) start fully damaged with
the pure mode II λ₀ and λ_f and κ = λ_f. They carry only the law's frictionless compression closure. Their exact
dissipation is the model offset.

**Reference.** LEFM uses the compliance of the same discretisation with the precrack faces closed (normal stiffness
K, no shear) on the grid a = 30, 31, …, 48 mm: P = √(2 b G_IIc / C′), Δ = C P. Simple beam theory gives
C = (2L³ + 3a³)/(8 E′ b h³). It is from memory, not read in this session, and is for comparison only.

**Control.** Deflection control through 0.025 mm steps, with halving as in ASM_Z3. If it fails, shear-separation
control continues with increment λ_f/20 = 1.5e-6 m, up to Δ = 3.6 mm.

## Checks

The medium mesh is Q9 200 × 8 (0.5 mm elements). Coarse is 100 × 4 and fine is 400 × 16 (each with 2 / 4 / 8
elements per arm). EN02–EN06 use the medium path, then unloading in 15 steps to Δ_end/2 and reloading to Δ_end.

| ID | Gate | Check | Threshold |
|---|---|---|---|
| EN01 | elastic | (a) C(a₀) on coarse, medium and fine: \|f − m\| ≤ \|m − c\|, and \|f − m\|/C_f. (b) Fine against simple beam theory, C_FE/C_beam (beam theory has no shear deformation and no root rotation). (c) The first-step secant P/Δ of the nonlinear medium model against 1/C_ref(a₀) of the linear reference: this checks that the reference's closed-precrack assumption matches the nonlinear contact state. Max precrack δ_n / max\|δ_s\| recorded | ≤ 1e-2; ∈ [1, 1.3]; 1e-6 |
| EN02 | Z11 control record | Δ = 3.6 mm reached with no rejection. Switch step, snap-back amplitude and the number of steps with decreasing Δ recorded. a_sep and a_dam non-decreasing on the loading path | reached; recorded; holds |
| EN03 | Z11 against LEFM | The LEFM curve restricted to a ≥ 38 mm must be monotone in Δ (stable branch). \|P − P_L(Δ)\|/P_L at every accepted loading step with Δ_L(38 mm) ≤ Δ ≤ 3.6 mm. Crack growth a_sep(end) − a₀ | monotone; ≤ 5e-2; ≥ 5 mm |
| EN04 | energy | \|W − (U_bulk + U_if + D_exact − offset)\|/W(end of loading) at every step, unloading and reloading included. Bracket on the new crack, (A − A_pre): G_Ic A_sep ≤ D_exact and D_exact ≤ G_IIc A_dam, since G_c(B) lies between G_Ic and G_IIc | ≤ 1e-2; hold (1e-9, 1e-6) |
| EN05 | mode mix | Mode mix B₀ at onset of every point damaged during the run (min and median recorded) | min ≥ 0.9 |
| EN06 | Z02 at structure level | As DCL06: unload secant; dissipation bitwise unchanged while unloading; reload \|ΔD\| ≤ 1e-9 D; a bitwise unchanged; reload P. Refusals: a₀ ≥ L, an ENF compliance crack ≥ L, separation component 2 | 1e-6; as stated; 1e-6; raise |
| EN07 (slow) | Z11 mesh sensitivity | Coarse and fine with the same control and increment. P_max: \|f − m\| ≤ \|m − c\| and \|f − m\|/P_f. Process zone a_dam − a_sep at the end of loading, in elements, on medium and fine. EN03 on fine | ≤ 1e-2; ≥ 3; monotone and ≤ 5e-2 |

Run: `python -m pytest tests/toporlogy/test_enf.py -q -s -p no:randomly -p no:cacheprovider -m "not slow"`, log
`docs/olcumler/asm_z11_ilk_kosu.txt`. EN07 runs with `--timeout=0`, log `docs/olcumler/asm_z11_slow_kosu.txt`.

Not claimed: friction on the crack faces, MMB (Z12), large deflection (Δ reaches 2.4 h in this small-displacement
model, an idealisation shared with the LEFM reference), or a published ENF comparison.

## Result (run 1, 2026-12-03 15:18, HEAD `5953b00`, log `docs/olcumler/asm_z11_ilk_kosu.txt`)

**NOT MET (method failure).** 6 failed (EN01–EN06), EN07 not run. All six failures have one cause: the path is
empty. The first deflection step, 0.025 mm, was rejected after 11 halvings (down to 1.2e-5 mm). Separation control
was then rejected at Δ = 0 after 9 halvings (`cuts=[11, 9]`, `rejected=0.0`). The linear LEFM reference itself was
computed: C(30 mm) = 6.437e-6 m/N.

Diagnosis (Newton iterates of the first step printed on the coarse mesh at Δ = 0.025/64 mm, script outside the
repository, disclosed here). In three-point bending, the precrack faces sit at zero gap and zero pressure
(Euler–Bernoulli arms of equal curvature). With the law's unilateral closure, a kink at δ_n = 0 (stiffness 0 in
tension for d = 1, K in compression), 43–58 precrack points switch between open and closed at |δ_n| ≈ 1e-12 m on
every iteration. The residual stalls at 0.9–2.3e-3 N against a force scale of 0.28 N (tolerance 1e-9 relative)
through 11 iterations. This is a degenerate complementarity, the worst case for a penalty kink under Newton, and
not a coding slip. No threshold was changed.

Disposition: the Z11 tests are kept at `5953b00` and not in the tree. ENF continues as ASM_Z11b with an opt-in
linear normal tie in the cohesive law (`normal_tie=True`) and a tie-validity check, preregistered before its first
run. The diagnostic that motivated it (coarse mesh, 40 steps to 1.0 mm, every step in one Newton iteration, max tie
tension 1.8e5 Pa) is disclosed in that record.
