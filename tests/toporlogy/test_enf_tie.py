"""ASM Z11b: end-notched flexure (ENF, mode II) on the cohesive interface elements with the normal tie of the cohesive
law (preregistration docs/foundations/prereg/ASM_Z11b_enf_tie.md; check IDs ET01–ET07). The ASM Z11 tests (unilateral
closure, IDs EN01–EN07) are kept at 5953b00; their run 1 is docs/olcumler/asm_z11_ilk_kosu.txt."""
from __future__ import annotations

import time

import numpy as np
import pytest

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh.delamination import (DCB, enf_beam_compliance, enf_compliance, enf_model, lefm_curve,
                                             opening_control, propagate_delamination, separation_control)

E, NU = 70e9, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
D2 = np.array([[LAM + 2 * MU, LAM, 0.0], [LAM, LAM + 2 * MU, 0.0], [0.0, 0.0, MU]])
E_PRIME = E / (1 - NU * NU)
MM = 1e-3
G_IC, G_IIC, S_STRENGTH = 300.0, 900.0, 60e6
SPEC = DCB(length=100 * MM, arm=1.5 * MM, a0=35 * MM, width=25 * MM)
MESHES = {"coarse": (100, 2), "medium": (200, 4), "fine": (400, 8)}
GRID = (30.0 + np.arange(19)) * MM
D_MAX = 3.6 * MM
DEFL = 0.025 * MM * np.arange(1, 145)
A_WINDOW = 38.0 * MM
INCREMENT = 2.0 * G_IIC / S_STRENGTH / 20.0                 # λf / 20 for pure mode II (λf = 2 G_IIc / S)


def law() -> CohesiveLaw:
    return CohesiveLaw(1e15, normal_strength=30e6, shear_strength=S_STRENGTH, G_Ic=G_IC, G_IIc=G_IIC, eta=2.25,
                       normal_tie=True)


def run_enf(name: str, unload: bool = False) -> dict:
    nx, ny = MESHES[name]
    t0 = time.perf_counter()
    model = enf_model(SPEC, D2, law(), nx, ny)
    path = propagate_delamination(model, DEFL, D_MAX, INCREMENT, component=1)
    n_load = n_unload = len(path.opening)
    if unload and path.rejected is None:
        d_end = path.opening[-1]
        opening_control(model, d_end * (1.0 - 0.5 * np.arange(1, 16) / 15), path=path)
        n_unload = len(path.opening)
        opening_control(model, np.append(d_end * (0.5 + 0.5 * np.arange(1, 15) / 15), d_end), path=path)
    t_path = time.perf_counter() - t0
    C = enf_compliance(SPEC, D2, law(), nx, ny, GRID)
    pre = model.point_x < SPEC.a0
    dA = model.interface.dA.reshape(-1)
    return {"model": model, "path": path, "arr": path.arrays(), "n_load": n_load, "n_unload": n_unload, "C": C,
            "curve": lefm_curve(GRID, C, G_IIC, SPEC.width), "le": SPEC.length / nx, "time": t_path,
            "A_pre": float(dA[pre].sum()), "pre": pre}


@pytest.fixture(scope="module")
def medium() -> dict:
    return run_enf("medium", unload=True)


def lefm_errors(run: dict) -> tuple[float, int, float, bool]:
    a, n, cv = run["arr"], run["n_load"], run["curve"]
    sel = cv["a"] >= A_WINDOW - 1e-12
    oc, pc = cv["opening"][sel], cv["load"][sel]
    mono = bool(np.all(np.diff(oc) > 0))
    d_start = float(oc[0])
    o, P = a["opening"][:n], a["load"][:n]
    win = (o >= d_start) & (o <= D_MAX)
    assert float(oc.max()) >= D_MAX
    PL = np.interp(o[win], oc, pc)
    return float((np.abs(P[win] - PL) / PL).max()) if win.any() else np.inf, int(win.sum()), d_start, mono


# --------------------------------------------------------------------------------------------------------- ET01
def test_ET01_elastic_compliance_beam_theory_and_contact_state(medium):
    Cs = {k: enf_compliance(SPEC, D2, law(), *MESHES[k], [SPEC.a0])[0] for k in ("coarse", "fine")}
    Cs["medium"] = float(np.interp(SPEC.a0, GRID, medium["C"]))
    fm, mc = abs(Cs["fine"] - Cs["medium"]) / Cs["fine"], abs(Cs["medium"] - Cs["coarse"]) / Cs["fine"]
    Cb = float(enf_beam_compliance(SPEC, [SPEC.a0], E_PRIME)[0])
    ratio = Cs["fine"] / Cb
    a = medium["arr"]
    sec = a["load"][0] / a["opening"][0]
    e_sec = abs(sec * Cs["medium"] - 1.0)
    m2 = enf_model(SPEC, D2, law(), *MESHES["medium"])
    opening_control(m2, [DEFL[0]])
    sep = m2.interface.separations(m2.problem.u)
    pre = m2.point_x < SPEC.a0
    dn = float(sep[pre, 0].max() / np.abs(sep[:, 1]).max())
    print(f"\nET01 C(a0) coarse {Cs['coarse']:.6e}, medium {Cs['medium']:.6e}, fine {Cs['fine']:.6e} m/N; |f-m|/C_f "
          f"{fm:.2e}, |m-c|/C_f {mc:.2e}; beam theory {Cb:.6e} (fine/beam {ratio:.4f}); first-step secant vs 1/C_ref "
          f"{e_sec:.1e}; max precrack opening / max |shear| {dn:.2e}")
    assert fm <= mc and fm <= 1e-2 and 1.0 <= ratio <= 1.3 and e_sec <= 1e-6


# --------------------------------------------------------------------------------------------------------- ET02
def test_ET02_reaches_target_control_record_monotone_crack(medium):
    p, a, n = medium["path"], medium["arr"], medium["n_load"]
    o = a["opening"][:n]
    back = np.maximum.accumulate(o) - o
    ndec = int(np.sum(np.diff(o) < 0))
    mono = bool(np.all(np.diff(a["a_sep"][:n]) >= 0) and np.all(np.diff(a["a_dam"][:n]) >= 0))
    print(f"\nET02 medium: rejected {p.rejected}; switch {p.switch}; final deflection {o[-1] / MM:.4f} mm after {n} "
          f"steps; snap-back amplitude {back.max() / MM * 1e3:.3f} um, steps with decreasing deflection {ndec}; crack "
          f"monotone {mono}; path time {medium['time']:.1f} s")
    assert p.rejected is None and o[-1] >= D_MAX * (1 - 1e-12) and mono


# --------------------------------------------------------------------------------------------------------- ET03
def test_ET03_propagation_against_lefm(medium):
    a, n = medium["arr"], medium["n_load"]
    err, nwin, d_start, mono = lefm_errors(medium)
    growth = a["a_sep"][n - 1] - SPEC.a0
    print(f"\nET03 medium vs LEFM ({nwin} steps, Delta >= {d_start / MM:.3f} mm, LEFM curve monotone for a >= 38 mm "
          f"{mono}): max rel {err:.2e}; P_max {a['load'][:n].max():.2f} N; final P {a['load'][n - 1]:.2f} N at "
          f"{a['opening'][n - 1] / MM:.4f} mm; a_sep {a['a_sep'][n - 1] / MM:.3f} mm, a_dam "
          f"{a['a_dam'][n - 1] / MM:.3f} mm")
    assert mono and nwin > 0 and err <= 5e-2 and growth >= 5 * MM


# --------------------------------------------------------------------------------------------------------- ET04
def test_ET04_energy_with_exact_dissipation(medium):
    a, n = medium["arr"], medium["n_load"]
    W, De = a["work"], a["dissipation_exact"]
    bal = np.abs(W - (a["bulk_energy"] + a["interface_energy"] + De)) / W[n - 1]
    As = a["area_sep"] - medium["A_pre"]
    Ad = a["area_dam"] - medium["A_pre"]
    lo = G_IC * As <= De * (1 + 1e-9) + 1e-12 * De[n - 1]
    hi = De <= G_IIC * Ad * (1 + 1e-6) + 1e-12 * De[n - 1]
    print(f"\nET04 balance max {bal.max():.2e} (W {W[n - 1]:.4e} J, D_exact {De[n - 1]:.4e} J, offset "
          f"{medium['model'].dissipation_offset:.4e} J); bracket violations {int((~lo).sum())} low, {int((~hi).sum())} "
          f"high")
    assert bal.max() <= 1e-2 and np.all(lo) and np.all(hi)


# --------------------------------------------------------------------------------------------------------- ET05
def test_ET05_tie_validity_and_mode_mix(medium):
    m, a, n = medium["model"], medium["arr"], medium["n_load"]
    st = m.problem.state
    new = (~medium["pre"]) & (st["lambda0"] > 0)
    B0 = st["mode_mix0"][new]
    assert a["opening"][-1] == a["opening"][n - 1]                          # final state = end of loading
    t_n = m.problem.law.K * m.interface.separations(m.problem.u)[:, 0]
    tens = np.maximum(t_n, 0.0)
    ratio = float(tens.max()) / m.problem.law.N
    e_tie = float(np.sum(0.5 * tens ** 2 / m.problem.law.K * m.interface.dA.reshape(-1))) / a["work"][n - 1]
    where = float(m.point_x[int(np.argmax(t_n))]) / MM
    print(f"\nET05 points damaged during the run {int(new.sum())}; onset mode mix min {B0.min():.4f}, max "
          f"{B0.max():.4f}; max tie tension {tens.max():.4e} Pa at x = {where:.2f} mm, / N {ratio:.2e}; tension tie "
          f"energy / W {e_tie:.1e}; max tie compression {max(-t_n.min(), 0.0):.4e} Pa")
    assert new.sum() > 0 and np.all(B0 == 1.0) and ratio <= 5e-2 and e_tie <= 1e-6


# --------------------------------------------------------------------------------------------------------- ET06
def test_ET06_unload_reload_from_end_and_refusals(medium):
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
    print(f"\nET06 from {o[n - 1] / MM:.4f} mm: unload secant {e_sec:.1e}; dissipation unchanged while unloading "
          f"{unl}; reload |dD|/D {dD / a['dissipation_exact'][n - 1]:.1e}; a unchanged {same_a}; reload P {e_re:.1e}")
    assert e_sec <= 1e-6 and unl and dD <= 1e-9 * a["dissipation_exact"][n - 1] and same_a and e_re <= 1e-6
    with pytest.raises(ValueError):
        enf_model(DCB(100 * MM, 1.5 * MM, 50 * MM, 25 * MM), D2, law(), *MESHES["coarse"])
    with pytest.raises(ValueError):
        enf_compliance(SPEC, D2, law(), *MESHES["coarse"], [55 * MM])
    m = enf_model(SPEC, D2, law(), *MESHES["coarse"])
    with pytest.raises(ValueError):
        separation_control(m, 1e-3, INCREMENT, component=2)


# --------------------------------------------------------------------------------------------------------- ET07
@pytest.fixture(scope="module")
def mesh_runs(medium) -> dict:
    return {"coarse": run_enf("coarse"), "medium": medium, "fine": run_enf("fine")}


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="ASM_Z11b run 1 (finding): P_max |f-m| 0.030 N > |m-c| 0.0054 N while all three "
                   "agree within 7.1e-5 of P_f, below the sampling of the peak by the 0.025 mm deflection steps (the "
                   "coarse and medium peaks lie at the switch to separation control, the fine one on the deflection "
                   "grid); post hoc ET07b")
def test_ET07_mesh_sensitivity(mesh_runs):
    runs = mesh_runs
    pmax, zone = {}, {}
    for k, r in runs.items():
        a, n = r["arr"], r["n_load"]
        o = a["opening"][:n]
        print(f"\nET07 {k}: rejected {r['path'].rejected}, switch {r['path'].switch}, steps {n}, final "
              f"{o[-1] / MM:.4f} mm, path time {r['time']:.1f} s")
        assert r["path"].rejected is None and o[-1] >= D_MAX * (1 - 1e-12)
        pmax[k] = float(a["load"][:n].max())
        zone[k] = float(a["a_dam"][n - 1] - a["a_sep"][n - 1]) / r["le"]
        print(f"ET07 {k}: P_max {pmax[k]:.3f} N, process zone at the end {zone[k]:.1f} elements")
    err, nwin, _, mono = lefm_errors(runs["fine"])
    fm, mc = abs(pmax["fine"] - pmax["medium"]), abs(pmax["medium"] - pmax["coarse"])
    print(f"ET07 fine vs LEFM ({nwin} steps, monotone {mono}): max rel {err:.2e}; P_max |f-m|/P_f "
          f"{fm / pmax['fine']:.2e}, |m-c|/P_f {mc / pmax['fine']:.2e}")
    assert fm <= mc and fm / pmax["fine"] <= 1e-2 and zone["medium"] >= 3 and zone["fine"] >= 3
    assert mono and err <= 5e-2


# --------------------------------------------------------------------------------------------------------- ET08
def test_ET08_normal_tie_material_point():
    tie, uni = law(), CohesiveLaw(1e15, 30e6, S_STRENGTH, G_IC, G_IIC, 2.25)
    K = tie.K
    s0 = tie.initial_state(4)
    dl = np.array([[2e-9, 0.0, 0.0], [-2e-9, 0.0, 0.0], [5e-8, 1e-7, 0.0], [-5e-8, 1e-7, 0.0]])
    u = tie.update(dl, s0)
    e_bil = float(np.abs(u.traction[:, 0] - K * dl[:, 0]).max() / (K * 5e-8))
    same_d = bool(u.trial_state["damage"][2] == u.trial_state["damage"][3] and u.trial_state["mode_mix0"][2] == 1.0)
    # pure shear path to full separation with an alternating normal separation: dissipation G_IIc exactly
    st = tie.initial_state(1)
    lf = 2.0 * G_IIC / S_STRENGTH
    for i, s in enumerate(np.linspace(0.0, 1.2 * lf, 241)[1:]):
        st = tie.update(np.array([[(-1) ** i * 1e-9, s, 0.0]]), st).trial_state
    e_g = abs(float(tie.cumulative_dissipation(st)[0]) / G_IIC - 1.0)
    # tangent by central differences at a softening state
    st1 = tie.update(np.array([[0.0, 0.5 * lf, 0.0]]), tie.initial_state(1)).trial_state
    x = np.array([[3e-9, 0.6 * lf, 1e-7]])
    Ct = tie.update(x, st1).tangent
    assert Ct is not None
    C = Ct[0]
    h = 1e-12
    Cn = np.column_stack([(tie.update(x + h * np.eye(3)[j], st1).traction[0]
                           - tie.update(x - h * np.eye(3)[j], st1).traction[0]) / (2 * h) for j in range(3)])
    e_t = float(np.abs(C - Cn).max() / np.abs(C).max())
    # the default (unilateral) law is unchanged by the option: tension carries (1 - d) K, compression K
    v = uni.update(dl, uni.initial_state(4))
    e_uni = float(np.abs(v.traction[:2, 0] - K * dl[:2, 0]).max() / (K * 2e-9))
    print(f"\nET08 bilateral normal traction {e_bil:.1e}; damage independent of delta_n {same_d}; pure shear "
          f"dissipation / G_IIc - 1 {e_g:.1e}; tangent vs differences {e_t:.1e}; unilateral law undamaged {e_uni:.1e}")
    assert e_bil <= 1e-15 and same_d and e_g <= 1e-12 and e_t <= 1e-6 and e_uni <= 1e-15


@pytest.mark.slow
def test_ET07b_posthoc_peak_spread_zone_and_fine_lefm(mesh_runs):
    """Post hoc (ASM_Z11b run 1): the ordering clause of ET07 is replaced by the spread of P_max over the three meshes,
    (max - min)/P_f <= 1e-3, a tenth of ET07's |f - m|/P_f bound; the zone and fine-LEFM clauses are ET07's."""
    pm = {k: float(r["arr"]["load"][:r["n_load"]].max()) for k, r in mesh_runs.items()}
    spread = (max(pm.values()) - min(pm.values())) / pm["fine"]
    zone = {k: float(r["arr"]["a_dam"][r["n_load"] - 1] - r["arr"]["a_sep"][r["n_load"] - 1]) / r["le"]
            for k, r in mesh_runs.items()}
    err, nwin, _, mono = lefm_errors(mesh_runs["fine"])
    print("\nET07b P_max " + ", ".join(f"{k} {v:.4f} N" for k, v in pm.items()) + f"; spread / P_f {spread:.1e}; "
          f"zone medium {zone['medium']:.1f}, fine {zone['fine']:.1f} elements; fine LEFM {err:.2e} ({nwin} steps)")
    assert all(r["path"].rejected is None for r in mesh_runs.values())
    assert spread <= 1e-3 and zone["medium"] >= 3 and zone["fine"] >= 3 and mono and err <= 5e-2
