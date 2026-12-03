# ASM_K1c — LaRC04 failure criteria, linear in-plane shear (preregistration)

Preregistered 2026-12-03 11:13 +0300 (clock), base `12c920f`, branch `claude/asm-1`. Production code
`src/toporlogy/core/larc04.py` (and the reference `pinho_davila_2005` in `references/_composites.py`) was written
before this record and only imported and checked with ruff and mypy. Tests: `tests/toporlogy/test_larc04.py`, written
after this record. Package reference: ASM file 07, K1 (LaRC04) and checks K01–K07.

## Source

NASA/TM-2005-213530 (Pinho, Dávila, Camanho, Iannucci, Robinson 2005), read in this session as PDF: Secs. 3.1–4.2
(pp. 8–39) and the Appendix (pp. 57–64). The equation map, the three printed inconsistencies (Eq. 139 vs Eq. 65 for τ^T;
Eq. 108 vs Table 6 #4 square; Eq. 109 vs Table 6 #5 strength) and the declared readings (unidirectional ply, kink-plane
choice, Eq. 148 in the ψ frame, χ(γ1m2m) at the solved strain, sign(0) = +1) are written in the module docstring and
are part of this record. Not implemented: non-linear shear (β ≠ 0), instability for non-linear shear, strength ratio,
progressive damage (K2), LaRC05, 3-D Hashin (K1a stays BLOCKED: the TM gives only the plane-stress Hashin forms, Table 1
p. 4).

Known property of the literal Table 6 (declared before the run): the matrix branch is chosen by the sign of σ22 only,
so σ33 compression with σ22 = 0 is evaluated by #1 (index 0); #1 contains σ22, τ23, τ12 but not σ33 or τ13, so it is
not invariant under rotation about the fibre axis. K03 tests invariance only for the criteria that search a plane.

## Material (partly from the TM, rest synthetic)

E-glass/LY556 from TM Table 3 (p. 40): E11 = 53.48 GPa, E22 = 17.7 GPa, G12 = 5.83 GPa, S^L = 66.5 MPa, Y^T = 37.5 MPa,
Y^C = 130.3 MPa, α₀ = 53°. Synthetic: ν12 = 0.278, X^T = 1140 MPa, X^C = 570 MPa; thin ply t = 0.125 mm,
G_Ic = 165 J/m², G_IIc = 540 J/m². Derived (hand, before the run): η^T = 0.2867, S^T = 49.09 MPa; unidirectional ply
η^L = 0.3884, φ^c ≈ 7.1°, φ⁰ ≈ 6.4°.

## Checks

| ID | Check | Threshold |
|---|---|---|
| K01 | Unidirectional ply: σ11 = X^T → #3 = 1; σ22 = Y^T → #1 = 1; τ12 = S^L → #1 = 1; σ22 = −Y^C → #2 = 1 at α = α₀; σ11 = −X^C → #4 = 1 with φ = φ^c, ψ = 0. Thick ply: σ22 = Y_is^T, τ12 = S_is^L → #1 = 1; σ22 = −Y^C → #2 = 1; σ11 = X^T → #3 = 1. Governing mode numbers as named | 1e-12 (#2, #4: 1e-12; α within 1e-6 rad) |
| K02a | #1 with g = 1 equals (σ22/Y_is)² + (τ12/S_is)² (TM Eq. 42) on 50 random (σ22 ≥ 0, τ12) states | 1e-14 rel |
| K02b | #2 plane stress: search vs dense oracle from Eq. 64 (1 000 001 angles) on 40 (σ22 < 0, τ12) states: search ≥ oracle − 1e-12 and search − oracle ≤ 1e-9 | as stated |
| K02c | Eq. 65 tractions equal the projection t = σn, n = (0, cos α, sin α), σn = n·t, τ^T = m·t, m = (0, −sin α, cos α), τ^L = e₁·t, on random 3-D states and angles; 3-D #2 search vs dense projection oracle as K02b | 1e-12 rel; as K02b |
| K03 | Rotation about the fibre axis (10 angles, random states): #2 (σ22, σ33 < 0 kept after rotation), #3, #4/#6 (principal kink plane), #5 unchanged. Negative controls: #1 changes (> 1e-3) for a state with σ33 ≠ 0 or τ13 ≠ 0; σ33 = −Y^C alone gives index 0 (literal branch, declared) | 1e-9 rel; > 1e-3; exact 0 |
| K04 | Raw index is not a strength ratio: for a mixed #1 state, FI(2σ)/FI(σ) differs from 2 and from 4 by > 1e-2; no strength-ratio method exists | > 1e-2; attribute absent |
| K05 | Angle convergence: n_angles ∈ {36, 90, 180, 720} give the same #2 maximum on 20 random 3-D states; a state with two local maxima of different height (dense grid shows ≥ 2): search equals the dense oracle | 1e-12 rel; as K02b |
| K06 | τ12 → −τ12 (τ13 = τ23 = 0) leaves #1, #2, #4, #6 unchanged; φ changes sign | 1e-14 rel |
| K07 | name "larc04_linear_shear"; the module exports no LaRC03/LaRC05 symbol | exact |
| K08 | η^T, S^T as Eqs. 136–137; φ^c satisfies X^C(sin φ cos φ − η^L sin²φ) = S^L (Eq. 88); in-situ strengths and g as Eqs. 132–135, 158–159; refusals: Eq. 141 discriminant < 0, φ⁰ ≤ 0, α₀ ∉ (45°, 90°), thin ply without t, unknown ply / kink plane, non-symmetric or non-(n, 3, 3) stress | 1e-14 rel; exact |
| K09 | Pure −X^C: φ = φ^c (derived: φ⁰G/(G − X^C) = φ^c); den = G12 + σ11 − σ2ψ ≤ 0 → status "instability", fibre inf, mode −1; branch triggers: #5 at σ11 < −Y^C with σ22 < 0; #6 at σ2m2m ≥ 0 and σ11 < −X^C/2, fibre 0 (no criterion) at σ11 = −200 MPa with σ22 = 30 MPa; "in_plane" equals "principal" when τ23 = 0 and σ22 ≥ σ33; batch of 8 equals single calls | 1e-12 rel; exact |

Run: `python -m pytest tests/toporlogy/test_larc04.py -q -s -p no:randomly -p no:cacheprovider`; log
`docs/olcumler/asm_k1c_ilk_kosu.txt`. Not claimed: experimental validity, the TM's figures reproduced (no digitized
data), non-linear shear, LaRC05, damage.

## Result (written after the run, 2026-12-03)

Two test-design corrections were made after this record was first written and **before** the commit (`6239a97` holds
the corrected text): the dense angle oracle was raised from 200 001 to 1 000 001 samples (its grid error, ~f''h²/8,
could reach ~6e-10 against the 1e-9 bound), and the K05 convergence set was changed from {12, 36, 180, 720} to
{36, 90, 180, 720} (12 samples can miss a peak by construction). **Run 1** (`docs/olcumler/asm_k1c_ilk_kosu.txt`):
11 passed. No change to code, tests or thresholds after the run.

| ID | Measured | Threshold |
|---|---|---|
| K01 | worst \|FI − 1\| 4.4e-16; α − α₀ = 0 (53° is a grid angle); φ/φ^c − 1 = 0; ψ = 0; modes as named | 1e-12; 1e-6 rad |
| K02a | 2.2e-16 | 1e-14 |
| K02b | search − oracle ∈ [0, 1.0e-11] | ≥ −1e-12, ≤ 1e-9 |
| K02c | Eq. 65 vs projection 2.2e-15; 3-D search − oracle ∈ [0, 4.6e-12] | 1e-12; as K02b |
| K03 | invariance 5.1e-16; #1 changes by 0.229 under rotation; σ33 = −Y^C alone → index 0 | 1e-9; > 1e-3; 0 |
| K04 | FI(2σ)/FI(σ) = 2.678 (g = 0.262) | differs from 2 and 4 by > 1e-2 |
| K05 | spread over n_angles 1.3e-15; competing maxima: 2 local maxima, search − oracle 4.0e-12 | 1e-12; as K02b |
| K06 | 0; φ changes sign | 1e-14 |
| K07 | name and no alias | exact |
| K08 | η^T = 0.2867, S^T = 49.094 MPa, η^L = 0.3884, φ^c = 7.097°, φ⁰ = 6.403° (hand: 0.2867, 49.09, 0.3884, ≈ 7.1°, ≈ 6.4°); thin ply Y_is = 172.7, S_is = 253.2 MPa; worst 2.2e-16; refusals raised | 1e-14 |
| K09 | instability status, fibre inf, mode −1; #5 = 0.2335 at (−200, −50) MPa; #6 = 1.1817 at (−400, 30) MPa (φ = 6.913°); fibre 0 at (−200, 30) MPa; "in_plane" = "principal"; batch = single | exact |

Reading. The implementation reproduces the TM's linear-shear LaRC04 as mapped: the uniaxial strengths give FI = 1 in
the named modes, the fracture-plane search matches dense independent oracles (projection tractions) to 1e-11, the
plane-searching and kinking criteria are invariant under rotation about the fibre axis, and the derived parameters match
the hand values. The literal Table 6 is not transversely isotropic (#1 and the σ22 branch test) — measured and declared,
not changed. Level: L1 (formula verification against the source text). Not shown: agreement with the TM's figures
(no digitized data), non-linear shear, experimental validity. V: none.
