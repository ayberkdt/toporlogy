# ASM_Z12 — mixed-mode bending (MMB) on the cohesive interface elements (preregistration)

Preregistered 2026-12-03 (clock in the commit), base `f302ee3` (ASM_Z11b preregistration; its fast run 1 passed and its
slow EN07 counterpart is running while this is written). Branch `claude/asm-1`. Package reference: ASM file 08, Z12
("MMB (mixed mode): benchmark geometry, beam/LEFM assumptions, compliance and fracture toughness, load-displacement
curve, crack length and energy release rate … at least 3 mesh levels … Record snap-back and control strategy").

Production code was written before this record and only imported and checked with ruff and mypy, all in
`src/toporlogy/fem/mesh/delamination.py`:
- `MMBModel`, `mmb_model`, `lever_control`, `lever_separation_control`, `propagate_mmb`, `mmb_compliance`,
  `mmb_mode_mix`, `mmb_beam_mode_ratio`.
- `lefm_curve` now also accepts one G_c per crack length. The scalar path is unchanged and is used by ASM_Z3/Z3c/Z11b.
- The module imports `crack_mesh` and `domain_integrals` from `jintegral`.

Tests are in `tests/toporlogy/test_mmb.py`, written before this record. No MMB run of any kind (not even the elastic
reference) was made before this record.

## Method (module docstring)

**Specimen.** As ASM_Z11b: h = 1.5 mm per arm, b = 25 mm, span 2L = 100 mm, a₀ = 35 mm, E = 70 GPa, ν = 0.3, plane
strain, Q9. The law has the default unilateral closure (not the tie): N = 30 MPa, S = 60 MPa, G_Ic = 300 J/m²,
G_IIc = 900 J/m², BK η = 2.25, K = 1e15 Pa/m. The precrack faces are free: the interface covers only x ≥ a₀ and
there is no contact. The reference verifies that the precrack opens.

**Lever.** The force pattern is P g, with g = +α on u_y at (0, 3h/2) and −1 on u_y at the saddle (L, 2h). The
supports are u_y = 0 at (0, h/2) and (2L, 0), and u_x = 0 at the saddle. The lever displacement Δ = g · u is
work-conjugate to P. α = 0.45, which for a lever arm c is α = c/(c + L), i.e. c = 0.818 L. Simple beam theory (from
memory) gives G_I/G_II = (4/3)(4α − 1)² = 0.853, so B ≈ 0.54.

**Control.** Lever control in 0.025 mm steps, halving as before. At the first rejection, local separation control
takes over on the normal separation of the leading point, increment λ_f,I/20 = 1e-6 m. Newton runs on (u_free, P)
with one augmented linear constraint.

**LEFM reference.**
- G(a) = P²/(2b) dC/da, from the lever compliance of the same discretisation: undamaged penalty interface for
  x ≥ a, free faces, one linear solve per a on the grid a = 30, 31, …, 48 mm, central differences.
- B(a) = G_II/G = K_II²/(K_I² + K_II²), from the ASM_L2b interaction integral on a monolithic Q9 mesh, 800 × 16
  (le = 0.125 mm), with a traction-free crack along y = h. Plateau weight r_in = 0.25 mm, r_out = 1.0 mm; the domain
  stays clear of the saddle, since a + r_out < L.
- G_c(B) is the law's BK toughness. The curve is P = √(2 b G_c(B(a)) / C′(a)), Δ = C P.
- D_MAX is the LEFM lever displacement of the medium reference at a = 46 mm. It is a rule, not a number, since no
  reference was computed before this record.

The cohesive mode mix (separation-based, at onset) and the LEFM energy partition are different quantities, so EM05
compares them only to 0.1.

## Checks

The medium path runs to D_MAX, then lever unloading in 15 steps to Δ_end/2 and reloading to Δ_end.

| ID | Gate | Check | Threshold |
|---|---|---|---|
| EM01 | elastic | (a) Lever C(a₀) coarse, medium and fine: \|f − m\| ≤ \|m − c\| and \|f − m\|/C_f. (b) Crack-mesh model: J(a₀) against G from its own compliance (central difference over ±1 mm). (c) Penalty-interface G(a₀)/J − 1 recorded. (d) Smallest precrack opening per newton on every grid a, in both references (free-crack validity). (e) First-step secant P/Δ of the medium path against 1/C_ref(a₀). (f) K_I > 0 on every grid a. B at 30, 35, 40, 45 and 48 mm and the beam-theory B recorded | ≤ 1e-2; ≤ 1e-2; —; > 0; 1e-6; holds |
| EM02 | Z12 control record | D_MAX reached with no rejection. Switch, snap-back amplitude and steps with decreasing Δ recorded. a_sep and a_dam non-decreasing. Vertical equilibrium \|R_left + R_right − P(1 − α)\|/max P at every step. Final g·u/Δ − 1 | reached; holds; ≤ 1e-8; ≤ 1e-9 |
| EM03 | Z12 against LEFM | LEFM curve monotone in Δ for a ≥ 38 mm. \|P − P_L(Δ)\|/P_L at every accepted loading step with Δ_L(38 mm) ≤ Δ ≤ D_MAX. Growth a_sep(end) − a₀ | monotone; ≤ 5e-2; ≥ 5 mm |
| EM04 | energy | \|W − (U_bulk + U_if + D_exact)\|/W(end of loading) at every step, unloading and reloading included. Bracket G_Ic A_sep ≤ D_exact ≤ G_IIc A_dam | ≤ 1e-2; holds (1e-9, 1e-6) |
| EM05 | mode mix | Points damaged during the run: \|median onset B₀ − B_LEFM(a₀)\|. Min, max and the LEFM B range over a₀..46 mm recorded | ≤ 0.1 |
| EM06 | Z02 at structure level | As DCL06/ET06: unload secant; dissipation bitwise unchanged while unloading; reload \|ΔD\| ≤ 1e-9 D; a bitwise unchanged; reload P. Refusals: α = 0.25 and 1, a₀ ≥ L, compliance crack ≥ L, J domain reaching the saddle, separation increment 0, G_c array of the wrong length | 1e-6; as stated; 1e-6; raise |
| EM07 (slow) | Z12 mesh sensitivity | Coarse and fine to the same D_MAX. P_max: \|f − m\| ≤ \|m − c\| and \|f − m\|/P_f. Process zone a_dam − a_sep at the end in elements, on medium and fine. EM03 on fine against the fine reference | ≤ 1e-2; ≥ 3; monotone and ≤ 5e-2 |

Run: `python -m pytest tests/toporlogy/test_mmb.py -q -s -p no:randomly -p no:cacheprovider -m "not slow"`, log
`docs/olcumler/asm_z12_ilk_kosu.txt`. EM07 runs with `--timeout=0`, log `docs/olcumler/asm_z12_slow_kosu.txt`.

Not claimed: the lever's own geometry and weight (the lever is its force pattern; no lever correction), large
deflection, crack-face contact (the faces are checked to stay open in the linear reference only), friction, a
published MMB comparison, or ASTM D6671 conformity (not read).

## Result

**Run 1, fast** (2026-12-03 15:38, HEAD `be3f502`, log `docs/olcumler/asm_z12_ilk_kosu.txt`): **4 passed (EM01, EM02,
EM04, EM06), 2 failed (EM03, EM05)**. The reference took 116 s and the medium path 143 s.

| ID | Measured |
|---|---|
| EM01 | Lever C(a₀) = 9.6554e-6 (coarse), 9.6741e-6 (medium) and 9.6826e-6 (fine) m/N; \|f − m\|/C_f = 8.8e-4 ≤ \|m − c\|/C_f = 1.9e-3. Crack-mesh J/G(compliance) − 1 = 2.4e-4. Penalty-interface G/J − 1 = +1.2e-3. Smallest precrack opening 4.6e-9 m/N (open on every grid a, both references). First-step secant 5.1e-11. K_I min 1.46e4 > 0. B = G_II/G = 0.5305, 0.5321, 0.5333, 0.5342 and 0.5335 at a = 30, 35, 40, 45 and 48 mm; beam theory (from memory) 0.5396. D_MAX = 2.8035 mm |
| EM02 | D_MAX reached after 113 lever-controlled steps, no switch, no snap-back. a_sep and a_dam monotone. Vertical equilibrium 8.2e-10. Final g·u/Δ − 1 = 6.4e-14 |
| EM03 | **Failed.** 19 steps in the window (Δ ≥ 2.371 mm), max \|P − P_L\|/P_L = 0.537. No point separated by D_MAX: a_sep = a₀, a_dam = 37.25 mm, P still rising (P_max = final P = 274.7 N) |
| EM04 | Balance 2.3e-6 (W = 0.394 J, D_exact = 9.07e-3 J). Bracket holds |
| EM05 | **Failed.** 14 points damaged. Onset B₀ min 0.588, median 0.980, max 1.000, against the LEFM B(a₀) = 0.532 (\|diff\| 0.448 > 0.1) |
| EM06 | Unload secant 4.9e-10. Dissipation bitwise unchanged while unloading. Reload \|ΔD\|/D = 3.3e-12. a unchanged. Reload P 3.7e-11. Refusals raise |

**Diagnosis**, disclosed and post hoc. The scripts are outside the repository: `mmb_diag.py` replays the medium path
to D_MAX, and `mmb_pc.py` evaluates the reference at 34, 35 and 36 mm.

- The first onset is at Δ = 1.025 mm (P = 104.5 N), on the four points nearest the tip. Their B₀ is 0.59–0.79, with
  δ_n > 0.
- The points from x = 36.4 mm on start damage with δ_n ≤ 0 under the bending compression ahead of the tip, so the
  law freezes B₀ = 1 (9 of 14 points have B₀ > 0.95). Their λ_f is that of G_IIc = 900 J/m². Opening reaches them
  later (δ_n ≈ 1e-6 m at the end), but the history rule of ASM_Z1 keeps λ₀, λ_f and B₀ from onset.
- At D_MAX the tip point has d = 0.9995 (λ = 1.88e-5 m against λ_f ≈ 2.4e-5 m computed here from its B₀ and the law; not printed by the script). No point is separated.
- The LEFM critical load at a₀ (G per P² = 8.16e-3 from the medium compliance) is 233.5 N with G_c(B = 0.532) =
  445 J/m², 332.1 N with G_IIc and 191.7 N with G_Ic. The cohesive P = 274.7 N at D_MAX corresponds to G = 616 J/m²
  with no separation yet, so the interface acts tougher than G_c(B_LEFM).

This is a property of the law's history rule for a mode mix that changes during the process: ASM_Z1 declared
non-proportional paths admissible but not verified against a published variable-mode law. It is not a coding slip,
since the reference, equilibrium, kinematics and energy checks pass. EM03 and EM05 are findings: strict xfails with
ledger entries. Thresholds are unchanged.

**Run 1, slow** (15:51, HEAD `be3f502`, log `docs/olcumler/asm_z12_slow_kosu.txt`): **EM07 failed** on its fine-LEFM
clause only: 5.36e-1 on 19 steps, the same finding as EM03.

| Mesh | P_max | Damaged length at the end | Path |
|---|---|---|---|
| coarse | 274.921 N | 2.1 elements | 113 steps, no switch, no separation by D_MAX |
| medium | 274.719 N | 4.5 elements | same |
| fine | 274.517 N | 9.1 elements | same |

The P_max clauses pass: \|f − m\|/P_f = 7.34e-4 ≤ \|m − c\|/P_f = 7.36e-4 and ≤ 1e-2. The damaged length a_dam − a_sep
is ≥ 3 elements on medium and fine; with a_sep = a₀ it is the damaged length, not a process zone behind a separated
crack. EM07 is a strict xfail with a ledger entry.

**Run 2** (16:06, HEAD `be3f502` plus the uncommitted strict xfails). Fast: **4 passed, 2 xfailed** (EM03, EM05), log
`docs/olcumler/asm_z12_kosu2.txt`. Slow: **1 xfailed** (EM07, same values), log `docs/olcumler/asm_z12_slow_kosu2.txt`.

Status: **PARTIAL**.
- Verified: the MMB elastic reference and its partition, lever control, equilibrium, energy, unload/reload, and P_max
  mesh ordering.
- Not verified: mixed-mode propagation against LEFM, because the cohesive law's toughness does not follow the mode
  mix of the crack. The next step is a variable-mode cohesive law from a read source; the frozen-onset rule of
  ASM_Z1 stays as it is.
