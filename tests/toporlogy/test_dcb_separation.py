"""ASM Z3c: DCB propagation past the opening-control stop with local separation control (preregistration
docs/foundations/prereg/ASM_Z3c_dcb_separation.md; check IDs DCL01–DCL06)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh.delamination import (DCB, dcb_model, lefm_compliance, lefm_curve, opening_control,
                                             propagate_delamination, separation_control)

E, NU = 70e9, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
D2 = np.array([[LAM + 2 * MU, LAM, 0.0], [LAM, LAM + 2 * MU, 0.0], [0.0, 0.0, MU]])
MM = 1e-3
G_IC, N_STRENGTH = 300.0, 30e6
SPEC = DCB(length=60 * MM, arm=1.5 * MM, a0=21 * MM, width=25 * MM)
MESHES = {"coarse": (80, 2), "medium": (160, 4), "fine": (320, 8)}
GRID = (18.0 + 0.75 * np.arange(27)) * MM
OPEN = 0.02 * MM * np.arange(1, 151)
A_WINDOW = 26.25 * MM
INCREMENT = 2.0 * G_IC / N_STRENGTH / 20.0                    # λf / 20 for pure mode I (λf = 2 G_Ic / N)


def law() -> CohesiveLaw:
    return CohesiveLaw(1e15, normal_strength=N_STRENGTH, shear_strength=60e6, G_Ic=G_IC, G_IIc=900.0, eta=2.25)


def finish(name: str, model, path, t0: float, unload: bool) -> dict:
    nx, ny = MESHES[name]
    n_load = n_unload = len(path.opening)
    if unload and path.rejected is None:
        d_end = path.opening[-1]
        opening_control(model, d_end * (1.0 - 0.5 * np.arange(1, 16) / 15), path=path)
        n_unload = len(path.opening)
        opening_control(model, np.append(d_end * (0.5 + 0.5 * np.arange(1, 15) / 15), d_end), path=path)
    t_path = time.perf_counter() - t0
    C = lefm_compliance(SPEC, D2, law(), nx, ny, GRID)
    return {"model": model, "path": path, "arr": path.arrays(), "n_load": n_load, "n_unload": n_unload, "C": C,
            "curve": lefm_curve(GRID, C, G_IC, SPEC.width), "le": SPEC.length / nx, "time": t_path}


def run_prop(name: str) -> dict:
    t0 = time.perf_counter()
    model = dcb_model(SPEC, D2, law(), *MESHES[name])
    path = propagate_delamination(model, OPEN, OPEN[-1], INCREMENT)
    return finish(name, model, path, t0, unload=False)


@pytest.fixture(scope="module")
def medium() -> dict:
    """The medium path stepped one separation-controlled step at a time, with an independent check after each step:
    the leading point chosen by the test from the committed state and the separation of the committed displacement
    at the recorded point."""
    t0 = time.perf_counter()
    model = dcb_model(SPEC, D2, law(), *MESHES["medium"])
    path = opening_control(model, OPEN)
    assert path.rejected is not None
    path.rejected = None
    path.switch = len(path.opening)
    it = model.interface
    lead_ok, err = [], []
    while path.opening[-1] < OPEN[-1] and path.rejected is None:
        d = model.problem.state["damage"]
        sep = it.separations(model.problem.u)[:, 0]
        cand = np.flatnonzero(d < 1.0)
        lead = int(cand[np.argmax(sep[cand])])
        n0 = len(path.opening)
        separation_control(model, OPEN[-1], INCREMENT, max_steps=1, path=path)
        if len(path.opening) == n0:
            break
        j, target = path.control[-1]
        lead_ok.append(j == lead)
        err.append(abs(float(it.separations(model.problem.u)[j, 0]) - target) / abs(target))
    run = finish("medium", model, path, t0, unload=True)
    run["lead_ok"], run["err"] = np.array(lead_ok), np.array(err)
    return run


def lefm_errors(run: dict) -> tuple[float, int, float]:
    a, n, cv = run["arr"], run["n_load"], run["curve"]
    d_start = float(cv["opening"][np.flatnonzero(np.isclose(cv["a"], A_WINDOW, rtol=0, atol=1e-12))[0]])
    o, P = a["opening"][:n], a["load"][:n]
    win = (o >= d_start) & (o <= OPEN[-1])
    assert float(cv["opening"].max()) >= OPEN[-1]
    PL = np.interp(o[win], cv["opening"], cv["load"])
    return float((np.abs(P[win] - PL) / PL).max()), int(win.sum()), d_start


def last_pass(run: dict, value: float) -> tuple[float, int]:
    """P interpolated at opening ``value`` on the last loading segment that crosses it, and the nearer step."""
    a, n = run["arr"], run["n_load"]
    o, P = a["opening"][:n], a["load"][:n]
    k = int(np.flatnonzero((o[:-1] <= value) & (o[1:] >= value))[-1])
    w = (value - o[k]) / (o[k + 1] - o[k])
    return float(P[k] + w * (P[k + 1] - P[k])), k if w < 0.5 else k + 1


# --------------------------------------------------------------------------------------------------------- DCL01
def test_DCL01_local_constraint(medium):
    p, a, n = medium["path"], medium["arr"], medium["n_load"]
    s = p.switch
    nl = n - s
    De = a["dissipation_exact"][:n]
    dDe = np.diff(De[s - 1:])
    cuts = np.asarray(p.cuts[-nl:], int) if nl else np.zeros(0, int)
    print(f"\nDCL01 medium: switch after {s} opening-controlled steps at {a['opening'][s - 1] / MM:.5f} mm; {nl} "
          f"separation-controlled steps (increment {INCREMENT:.1e} m, halvings {int(cuts.sum())}); leading point as "
          f"chosen by the test {int(medium['lead_ok'].sum())}/{len(medium['lead_ok'])}; max |sep - target|/target "
          f"{medium['err'].max():.1e}; min dD_exact {dDe.min():.2e} J (D {De[-1]:.4e} J)")
    assert nl > 0 and len(medium["err"]) == nl and np.all(medium["lead_ok"])
    assert medium["err"].max() <= 1e-9 and dDe.min() >= -1e-12 * De[-1]


# --------------------------------------------------------------------------------------------------------- DCL02
def test_DCL02_reaches_target_snapback_record_monotone_crack(medium):
    p, a, n = medium["path"], medium["arr"], medium["n_load"]
    o = a["opening"][:n]
    back = np.maximum.accumulate(o) - o
    ndec = int(np.sum(np.diff(o) < 0))
    mono = bool(np.all(np.diff(a["a_sep"][:n]) >= 0) and np.all(np.diff(a["a_dam"][:n]) >= 0))
    print(f"\nDCL02 medium: rejected {p.rejected}; final opening {o[-1] / MM:.4f} mm after {n} steps; snap-back "
          f"amplitude {back.max() / MM * 1e3:.3f} um, steps with decreasing opening {ndec}; crack monotone {mono}; "
          f"path time {medium['time']:.1f} s")
    assert p.rejected is None and o[-1] >= OPEN[-1] and mono


# --------------------------------------------------------------------------------------------------------- DCL03
def test_DCL03_propagation_against_lefm(medium):
    a, n = medium["arr"], medium["n_load"]
    err, nwin, d_start = lefm_errors(medium)
    growth = a["a_sep"][n - 1] - SPEC.a0
    print(f"\nDCL03 medium vs LEFM ({nwin} steps, Delta >= {d_start / MM:.3f} mm): max rel {err:.2e}; final P "
          f"{a['load'][n - 1]:.3f} N at {a['opening'][n - 1] / MM:.4f} mm; a_sep {a['a_sep'][n - 1] / MM:.3f} mm, "
          f"a_dam {a['a_dam'][n - 1] / MM:.3f} mm")
    assert nwin > 0 and err <= 5e-2 and growth >= 5 * MM


# --------------------------------------------------------------------------------------------------------- DCL04
def test_DCL04_energy_with_exact_dissipation(medium):
    a, n = medium["arr"], medium["n_load"]
    W, De = a["work"], a["dissipation_exact"]
    bal = np.abs(W - (a["bulk_energy"] + a["interface_energy"] + De)) / W[n - 1]
    lo = G_IC * a["area_sep"] <= De * (1 + 1e-9)
    hi = De <= G_IC * a["area_dam"] * (1 + 1e-6)
    print(f"\nDCL04 balance max {bal.max():.2e} (W {W[n - 1]:.4e} J, D_exact {De[n - 1]:.4e} J, law sum "
          f"{a['dissipation'][n - 1]:.4e} J); bracket violations {int((~lo).sum())} low, {int((~hi).sum())} high")
    assert bal.max() <= 1e-2 and np.all(lo) and np.all(hi)


# --------------------------------------------------------------------------------------------------------- DCL05
@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="ASM_Z3c run 1 (finding): P(2.5 mm) |f-m|/P_f 1.22e-3 > |m-c|/P_f 9.22e-4; "
                   "mesh differences are at the level of the point-by-point separation sawtooth; post hoc DCL05b")
def test_DCL05_mesh_sensitivity(medium):
    runs = {"coarse": run_prop("coarse"), "medium": medium, "fine": run_prop("fine")}
    pmax, p25, zone = {}, {}, {}
    for k, r in runs.items():
        a, n = r["arr"], r["n_load"]
        o = a["opening"][:n]
        back = np.maximum.accumulate(o) - o
        print(f"\nDCL05 {k}: rejected {r['path'].rejected}, switch {r['path'].switch}, steps {n}, final "
              f"{o[-1] / MM:.4f} mm, snap-back {back.max() / MM * 1e3:.3f} um, path time {r['time']:.1f} s")
        assert r["path"].rejected is None and o[-1] >= OPEN[-1]
        pmax[k] = float(a["load"][:n].max())
        p25[k], i = last_pass(r, 2.5 * MM)
        zone[k] = float(a["a_dam"][i] - a["a_sep"][i]) / r["le"]
        print(f"DCL05 {k}: P_max {pmax[k]:.4f} N, P(2.5 mm) {p25[k]:.4f} N, process zone {zone[k]:.1f} elements")
    err, nwin, _ = lefm_errors(runs["fine"])
    print(f"DCL05 fine vs LEFM ({nwin} steps): max rel {err:.2e}")
    ok = True
    for q in (pmax, p25):
        fm, mc = abs(q["fine"] - q["medium"]), abs(q["medium"] - q["coarse"])
        print(f"DCL05 |f-m|/P_f {fm / q['fine']:.2e}, |m-c|/P_f {mc / q['fine']:.2e}")
        ok = ok and fm <= mc and fm / q["fine"] <= 1e-2
    assert ok and zone["medium"] >= 3 and zone["fine"] >= 3 and err <= 5e-2


@pytest.mark.slow
def test_DCL05b_posthoc_mesh_differences_within_path_oscillation(medium):
    """Post hoc (ASM_Z3c run 1): the mesh-to-mesh differences of P_max and P(2.5 mm) are compared with the largest
    deviation from LEFM in the propagation window of the medium and fine paths (the sawtooth of point-by-point
    separation), which bounds how far a single interpolated value can resolve mesh convergence."""
    runs = {"coarse": run_prop("coarse"), "medium": medium, "fine": run_prop("fine")}
    amp = {k: lefm_errors(r)[0] for k, r in runs.items()}
    diffs = []
    for name, f in (("P_max", lambda r: float(r["arr"]["load"][:r["n_load"]].max())),
                    ("P(2.5 mm)", lambda r: last_pass(r, 2.5 * MM)[0])):
        v = {k: f(r) for k, r in runs.items()}
        d = (abs(v["fine"] - v["medium"]) / v["fine"], abs(v["medium"] - v["coarse"]) / v["fine"])
        diffs += list(d)
        print(f"\nDCL05b {name}: |f-m|/P_f {d[0]:.2e}, |m-c|/P_f {d[1]:.2e}")
    print("DCL05b LEFM deviation in the window: " + ", ".join(f"{k} {a:.2e}" for k, a in amp.items()))
    assert max(diffs) <= max(amp["medium"], amp["fine"]) and amp["fine"] <= 5e-2


# --------------------------------------------------------------------------------------------------------- DCL06
def test_DCL06_unload_reload_from_end_and_refusal(medium):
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
    print(f"\nDCL06 from {o[n - 1] / MM:.4f} mm: unload secant {e_sec:.1e}; dissipation unchanged while unloading "
          f"{unl}; reload |dD|/D {dD / a['dissipation_exact'][n - 1]:.1e}; a unchanged {same_a}; reload P {e_re:.1e}")
    assert e_sec <= 1e-6 and unl and dD <= 1e-9 * a["dissipation_exact"][n - 1] and same_a and e_re <= 1e-6
    m = dcb_model(SPEC, D2, law(), *MESHES["coarse"])
    for bad in (0.0, -1e-6, float("nan")):
        with pytest.raises(ValueError):
            separation_control(m, 1e-3, bad)
