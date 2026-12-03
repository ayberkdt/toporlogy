"""ASM Z12: mixed-mode bending (MMB) on the cohesive interface elements (preregistration
docs/foundations/prereg/ASM_Z12_mmb.md; check IDs EM01–EM07)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh.delamination import (DCB, lefm_curve, lever_control, lever_separation_control,
                                             mmb_beam_mode_ratio, mmb_compliance, mmb_mode_mix, mmb_model,
                                             propagate_mmb)

E, NU = 70e9, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
D2 = np.array([[LAM + 2 * MU, LAM, 0.0], [LAM, LAM + 2 * MU, 0.0], [0.0, 0.0, MU]])
MM = 1e-3
G_IC, G_IIC, N_STRENGTH, S_STRENGTH = 300.0, 900.0, 30e6, 60e6
SPEC = DCB(length=100 * MM, arm=1.5 * MM, a0=35 * MM, width=25 * MM)
ALPHA = 0.45
MESHES = {"coarse": (100, 2), "medium": (200, 4), "fine": (400, 8)}
MIX_MESH = (800, 8)                                          # le = 0.125 mm for the interaction integral
R_IN, R_OUT = 0.25 * MM, 1.0 * MM                            # 2 and 8 elements of MIX_MESH
GRID = (30.0 + np.arange(19)) * MM
A_STOP = 46.0 * MM                                           # D_MAX = LEFM lever displacement at a = 46 mm
A_WINDOW = 38.0 * MM
STEP = 0.025 * MM
INCREMENT = 2.0 * G_IC / N_STRENGTH / 20.0                  # λf / 20 for pure mode I (normal separation)


def law() -> CohesiveLaw:
    return CohesiveLaw(1e15, normal_strength=N_STRENGTH, shear_strength=S_STRENGTH, G_Ic=G_IC, G_IIc=G_IIC, eta=2.25)


@pytest.fixture(scope="module")
def reference() -> dict:
    t0 = time.perf_counter()
    mix = mmb_mode_mix(SPEC, D2, E, NU, "strain", ALPHA, *MIX_MESH, GRID, R_IN, R_OUT)
    ref = {k: mmb_compliance(SPEC, D2, law(), *MESHES[k], ALPHA, GRID) for k in MESHES}
    Gc = law().toughness(mix["B"])
    curves = {k: lefm_curve(GRID, ref[k]["C"], Gc, SPEC.width) for k in MESHES}
    d_max = float(np.interp(A_STOP, curves["medium"]["a"], curves["medium"]["opening"]))
    return {"mix": mix, "ref": ref, "curves": curves, "d_max": d_max, "time": time.perf_counter() - t0}


def run_mmb(name: str, d_max: float, unload: bool = False) -> dict:
    nx, ny = MESHES[name]
    t0 = time.perf_counter()
    model = mmb_model(SPEC, D2, law(), nx, ny, ALPHA)
    levers = np.append(np.arange(1, int(d_max / STEP) + 1) * STEP, d_max)
    levers = levers[np.append(np.diff(levers) > 1e-12 * d_max, True)]
    path = propagate_mmb(model, levers, d_max, INCREMENT)
    n_load = n_unload = len(path.opening)
    if unload and path.rejected is None:
        d_end = path.opening[-1]
        lever_control(model, d_end * (1.0 - 0.5 * np.arange(1, 16) / 15), path=path)
        n_unload = len(path.opening)
        lever_control(model, np.append(d_end * (0.5 + 0.5 * np.arange(1, 15) / 15), d_end), path=path)
    return {"model": model, "path": path, "arr": path.arrays(), "n_load": n_load, "n_unload": n_unload,
            "le": SPEC.length / nx, "time": time.perf_counter() - t0}


@pytest.fixture(scope="module")
def medium(reference) -> dict:
    return run_mmb("medium", reference["d_max"], unload=True)


def lefm_errors(run: dict, curve: dict, d_max: float) -> tuple[float, int, float, bool]:
    a, n = run["arr"], run["n_load"]
    sel = curve["a"] >= A_WINDOW - 1e-12
    oc, pc = curve["opening"][sel], curve["load"][sel]
    mono = bool(np.all(np.diff(oc) > 0))
    d_start = float(oc[0])
    o, P = a["opening"][:n], a["load"][:n]
    win = (o >= d_start) & (o <= d_max * (1 + 1e-12))
    PL = np.interp(o[win], oc, pc)
    return float((np.abs(P[win] - PL) / PL).max()) if win.any() else np.inf, int(win.sum()), d_start, mono


# --------------------------------------------------------------------------------------------------------- EM01
def test_EM01_elastic_reference_partition_and_free_crack(reference, medium):
    mix, ref = reference["mix"], reference["ref"]
    i0 = int(np.argmin(np.abs(GRID - SPEC.a0)))
    Cs = {k: float(ref[k]["C"][i0]) for k in MESHES}
    fm, mc = abs(Cs["fine"] - Cs["medium"]) / Cs["fine"], abs(Cs["medium"] - Cs["coarse"]) / Cs["fine"]
    dC = (mix["C"][i0 + 1] - mix["C"][i0 - 1]) / (GRID[i0 + 1] - GRID[i0 - 1])
    G_mesh = dC / (2.0 * SPEC.width)                                     # per P² (P = 1)
    e_J = abs(mix["J"][i0] / G_mesh - 1.0)
    dCp = (ref["medium"]["C"][i0 + 1] - ref["medium"]["C"][i0 - 1]) / (GRID[i0 + 1] - GRID[i0 - 1])
    e_pen = dCp / (2.0 * SPEC.width) / mix["J"][i0] - 1.0
    gaps = min(float(mix["gap_min"].min()), *(float(ref[k]["gap_min"].min()) for k in MESHES))
    a = medium["arr"]
    sec = a["load"][0] / a["opening"][0]
    e_sec = abs(sec * Cs["medium"] - 1.0)
    rb = mmb_beam_mode_ratio(ALPHA)
    print(f"\nEM01 lever C(a0) coarse {Cs['coarse']:.6e}, medium {Cs['medium']:.6e}, fine {Cs['fine']:.6e} m/N; "
          f"|f-m|/C_f {fm:.2e}, |m-c|/C_f {mc:.2e}; crack mesh J / G(compliance) - 1 {e_J:.2e}; penalty-interface "
          f"G / J - 1 {e_pen:+.2e}; min crack-face opening per N {gaps:.3e} m; first-step secant vs 1/C_ref "
          f"{e_sec:.1e}")
    print("EM01 B = G_II/G at a = 30, 35, 40, 45, 48 mm: " + ", ".join(f"{mix['B'][int(np.argmin(np.abs(GRID - x * MM)))]:.4f}"
                                                                  for x in (30, 35, 40, 45, 48))
          + f"; K_I min {mix['K_I'].min():.4e}; beam theory G_I/G_II {rb:.4f} -> B {1 / (1 + rb):.4f}; reference "
          f"time {reference['time']:.1f} s; D_MAX {reference['d_max'] / MM:.4f} mm")
    assert fm <= mc and fm <= 1e-2 and e_J <= 1e-2 and gaps > 0.0 and e_sec <= 1e-6
    assert float(mix["K_I"].min()) > 0.0


# --------------------------------------------------------------------------------------------------------- EM02
def test_EM02_reaches_target_control_record_kinematics_equilibrium(reference, medium):
    p, a, n, m = medium["path"], medium["arr"], medium["n_load"], medium["model"]
    o = a["opening"][:n]
    back = np.maximum.accumulate(o) - o
    ndec = int(np.sum(np.diff(o) < 0))
    mono = bool(np.all(np.diff(a["a_sep"][:n]) >= 0) and np.all(np.diff(a["a_dam"][:n]) >= 0))
    R = np.asarray(p.reactions, float)
    P = a["load"]
    e_eq = float((np.abs(R[:, 0] + R[:, 2] - P * (1.0 - ALPHA)) / np.abs(P).max()).max())
    e_kin = abs(float(m.pattern @ m.problem.u) / a["opening"][-1] - 1.0)
    print(f"\nEM02 medium: rejected {p.rejected}; switch {p.switch}; final lever displacement {o[-1] / MM:.4f} mm "
          f"(D_MAX {reference['d_max'] / MM:.4f}) after {n} steps; snap-back amplitude {back.max() / MM * 1e3:.3f} um, "
          f"steps with decreasing displacement {ndec}; crack monotone {mono}; vertical equilibrium {e_eq:.1e}; final "
          f"g.u / Delta - 1 {e_kin:.1e}; path time {medium['time']:.1f} s")
    assert p.rejected is None and o[-1] >= reference["d_max"] * (1 - 1e-12) and mono
    assert e_eq <= 1e-8 and e_kin <= 1e-9


# --------------------------------------------------------------------------------------------------------- EM03
@pytest.mark.xfail(strict=True, reason="ASM_Z12 run 1 (finding): no point separated by D_MAX = 2.8035 mm (a_sep = a0, "
                   "P still rising, 274.7 N, 5.37e-1 above LEFM); G at the end 616 J/m^2 against G_c(B = 0.532) = 445: "
                   "the points ahead of the tip start damage in shear with delta_n <= 0 and the law freezes B0 = 1 "
                   "(ASM_Z1 history rule, declared unverified for non-proportional paths)")
def test_EM03_propagation_against_mixed_mode_lefm(reference, medium):
    a, n = medium["arr"], medium["n_load"]
    err, nwin, d_start, mono = lefm_errors(medium, reference["curves"]["medium"], reference["d_max"])
    growth = a["a_sep"][n - 1] - SPEC.a0
    print(f"\nEM03 medium vs mixed-mode LEFM ({nwin} steps, Delta >= {d_start / MM:.3f} mm, LEFM curve monotone for "
          f"a >= 38 mm {mono}): max rel {err:.2e}; P_max {a['load'][:n].max():.2f} N; final P {a['load'][n - 1]:.2f} N "
          f"at {a['opening'][n - 1] / MM:.4f} mm; a_sep {a['a_sep'][n - 1] / MM:.3f} mm, a_dam "
          f"{a['a_dam'][n - 1] / MM:.3f} mm")
    assert mono and nwin > 0 and err <= 5e-2 and growth >= 5 * MM


# --------------------------------------------------------------------------------------------------------- EM04
def test_EM04_energy_with_exact_dissipation(medium):
    a, n = medium["arr"], medium["n_load"]
    W, De = a["work"], a["dissipation_exact"]
    bal = np.abs(W - (a["bulk_energy"] + a["interface_energy"] + De)) / W[n - 1]
    As, Ad = a["area_sep"], a["area_dam"]
    lo = G_IC * As <= De * (1 + 1e-9) + 1e-12 * De[n - 1]
    hi = De <= G_IIC * Ad * (1 + 1e-6) + 1e-12 * De[n - 1]
    print(f"\nEM04 balance max {bal.max():.2e} (W {W[n - 1]:.4e} J, D_exact {De[n - 1]:.4e} J); bracket violations "
          f"{int((~lo).sum())} low, {int((~hi).sum())} high")
    assert bal.max() <= 1e-2 and np.all(lo) and np.all(hi)


# --------------------------------------------------------------------------------------------------------- EM05
@pytest.mark.xfail(strict=True, reason="ASM_Z12 run 1 (finding): median onset B0 0.980 against the LEFM partition "
                   "B(a0) 0.532 (|diff| 0.448); 9 of 14 damaged points start with B0 > 0.95, the onset mix of a "
                   "point ahead of the tip is not the energy partition of the crack")
def test_EM05_onset_mode_mix_against_lefm_partition(reference, medium):
    st = medium["model"].problem.state
    new = st["lambda0"] > 0
    B0 = st["mode_mix0"][new]
    i0 = int(np.argmin(np.abs(GRID - SPEC.a0)))
    BL = float(reference["mix"]["B"][i0])
    BLw = reference["mix"]["B"][(SPEC.a0 - 1e-12 <= GRID) & (GRID <= A_STOP + 1e-12)]
    med = float(np.median(B0))
    print(f"\nEM05 points damaged {int(new.sum())}; onset mode mix min {B0.min():.4f}, median {med:.4f}, max "
          f"{B0.max():.4f}; LEFM B(a0) {BL:.4f}, B over a0..46 mm {BLw.min():.4f}..{BLw.max():.4f}; |median - B(a0)| "
          f"{abs(med - BL):.3f}")
    assert new.sum() > 0 and abs(med - BL) <= 0.1


# --------------------------------------------------------------------------------------------------------- EM06
def test_EM06_unload_reload_and_refusals(medium):
    a, n, nu = medium["arr"], medium["n_load"], medium["n_unload"]
    o = a["opening"]
    assert medium["path"].rejected is None
    iu = np.arange(n, nu)
    assert len(iu) >= 15 and len(o) - nu >= 15 and o[-1] == o[n - 1]
    k_end = a["load"][n - 1] / o[n - 1]
    e_sec = float(np.abs(a["load"][iu] / o[iu] / k_end - 1.0).max())
    unl = bool(np.all(a["dissipation"][n:nu] == a["dissipation"][n - 1])
               and np.all(a["dissipation_exact"][n:nu] == a["dissipation_exact"][n - 1]))
    dD = max(float(np.abs(a["dissipation"][nu:] - a["dissipation"][n - 1]).max()),
             float(np.abs(a["dissipation_exact"][nu:] - a["dissipation_exact"][n - 1]).max()))
    same_a = bool(np.all(a["a_sep"][n:] == a["a_sep"][n - 1]) and np.all(a["a_dam"][n:] == a["a_dam"][n - 1]))
    e_re = abs(a["load"][-1] / a["load"][n - 1] - 1.0)
    print(f"\nEM06 from {o[n - 1] / MM:.4f} mm: unload secant {e_sec:.1e}; dissipation unchanged while unloading "
          f"{unl}; reload |dD|/D {dD / a['dissipation_exact'][n - 1]:.1e}; a unchanged {same_a}; reload P {e_re:.1e}")
    assert e_sec <= 1e-6 and unl and dD <= 1e-9 * a["dissipation_exact"][n - 1] and same_a and e_re <= 1e-6
    for alpha in (0.25, 1.0):
        with pytest.raises(ValueError):
            mmb_model(SPEC, D2, law(), *MESHES["coarse"], alpha)
    with pytest.raises(ValueError):
        mmb_model(DCB(100 * MM, 1.5 * MM, 50 * MM, 25 * MM), D2, law(), *MESHES["coarse"], ALPHA)
    with pytest.raises(ValueError):
        mmb_compliance(SPEC, D2, law(), *MESHES["coarse"], ALPHA, [55 * MM])
    with pytest.raises(ValueError):
        mmb_mode_mix(SPEC, D2, E, NU, "strain", ALPHA, *MESHES["coarse"], [49.5 * MM], R_IN, R_OUT)
    with pytest.raises(ValueError):
        lever_separation_control(mmb_model(SPEC, D2, law(), *MESHES["coarse"], ALPHA), 1e-3, 0.0)
    with pytest.raises(ValueError):
        lefm_curve(GRID, np.linspace(1.0, 2.0, len(GRID)), np.ones(3), SPEC.width)


# --------------------------------------------------------------------------------------------------------- EM07
@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="ASM_Z12 run 1 (finding, as EM03): fine vs LEFM 5.36e-1, no separation by "
                   "D_MAX on any mesh; the P_max clauses (|f-m|/P_f 7.34e-4 <= |m-c|/P_f 7.36e-4) and the damaged "
                   "length (4.5 medium, 9.1 fine elements) pass")
def test_EM07_mesh_sensitivity(reference, medium):
    runs = {"coarse": run_mmb("coarse", reference["d_max"]), "medium": medium,
            "fine": run_mmb("fine", reference["d_max"])}
    pmax, zone = {}, {}
    for k, r in runs.items():
        a, n = r["arr"], r["n_load"]
        o = a["opening"][:n]
        print(f"\nEM07 {k}: rejected {r['path'].rejected}, switch {r['path'].switch}, steps {n}, final "
              f"{o[-1] / MM:.4f} mm, path time {r['time']:.1f} s")
        assert r["path"].rejected is None and o[-1] >= reference["d_max"] * (1 - 1e-12)
        pmax[k] = float(a["load"][:n].max())
        zone[k] = float(a["a_dam"][n - 1] - a["a_sep"][n - 1]) / r["le"]
        print(f"EM07 {k}: P_max {pmax[k]:.3f} N, process zone at the end {zone[k]:.1f} elements")
    err, nwin, _, mono = lefm_errors(runs["fine"], reference["curves"]["fine"], reference["d_max"])
    fm, mc = abs(pmax["fine"] - pmax["medium"]), abs(pmax["medium"] - pmax["coarse"])
    print(f"EM07 fine vs LEFM ({nwin} steps, monotone {mono}): max rel {err:.2e}; P_max |f-m|/P_f "
          f"{fm / pmax['fine']:.2e}, |m-c|/P_f {mc / pmax['fine']:.2e}")
    assert fm <= mc and fm / pmax["fine"] <= 1e-2 and zone["medium"] >= 3 and zone["fine"] >= 3
    assert mono and err <= 5e-2
