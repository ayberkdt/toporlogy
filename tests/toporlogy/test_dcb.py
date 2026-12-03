"""ASM Z3 slice: double cantilever beam, mode I, on the Z2 cohesive interface elements (preregistration
docs/foundations/prereg/ASM_Z3_dcb.md; check IDs DC01–DC06)."""
from __future__ import annotations

import math
import time
import zlib

import numpy as np
import pytest

from toporlogy.core.cohesive import CohesiveLaw
from toporlogy.fem.mesh import kernels as kn
from toporlogy.fem.mesh.delamination import (DCB, beam_theory_compliance, dcb_model, lefm_compliance, lefm_curve,
                                             opening_control)
from toporlogy.fem.mesh.interface import CohesiveProblem, InterfaceElements, split_mesh
from toporlogy.fem.mesh.mesh import perturb, rectangle
from toporlogy.fem.mesh.quadrature import rule

RNG = np.random.default_rng(20261203)


@pytest.fixture(autouse=True)
def _rng_per_test(request):
    """Per-test reseed: the draws of a test do not depend on the test order."""
    seed = zlib.crc32(f"20261203-z3:{request.node.name}".encode())
    RNG.bit_generator.state = np.random.default_rng(seed).bit_generator.state


E, NU = 70e9, 0.3
LAM, MU = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
EP = E / (1 - NU ** 2)
D2 = np.array([[LAM + 2 * MU, LAM, 0.0], [LAM, LAM + 2 * MU, 0.0], [0.0, 0.0, MU]])
MM = 1e-3
G_IC = 300.0
SPEC = DCB(length=60 * MM, arm=1.5 * MM, a0=21 * MM, width=25 * MM)
MESHES = {"coarse": (80, 2), "medium": (160, 4), "fine": (320, 8)}
GRID = (18.0 + 0.75 * np.arange(27)) * MM
OPEN = 0.02 * MM * np.arange(1, 151)
UNLOAD = (3.0 - 0.1 * np.arange(1, 16)) * MM
RELOAD = np.concatenate([(1.5 + 0.1 * np.arange(1, 15)) * MM, OPEN[-1:]])
A_WINDOW = 26.25 * MM


def law() -> CohesiveLaw:
    return CohesiveLaw(1e15, normal_strength=30e6, shear_strength=60e6, G_Ic=G_IC, G_IIc=900.0, eta=2.25)


def run_mesh(name: str, unload: bool = False) -> dict:
    nx, ny = MESHES[name]
    t0 = time.perf_counter()
    model = dcb_model(SPEC, D2, law(), nx, ny)
    path = opening_control(model, OPEN, tol=1e-9, max_iter=30, max_cuts=10)
    n_load = n_unload = len(path.opening)
    if unload and path.rejected is None:
        opening_control(model, UNLOAD, tol=1e-9, max_iter=30, max_cuts=10, path=path)
        n_unload = len(path.opening)
        opening_control(model, RELOAD, tol=1e-9, max_iter=30, max_cuts=10, path=path)
    elif unload:
        # post hoc (ASM_Z3 Result): opening control stopped at a limit point; unload from the last reached opening
        d_r = path.opening[-1]
        opening_control(model, d_r * (1.0 - 0.5 * np.arange(1, 16) / 15), tol=1e-9, max_iter=30, max_cuts=10,
                        path=path)
        n_unload = len(path.opening)
        opening_control(model, np.append(d_r * (0.5 + 0.5 * np.arange(1, 15) / 15), d_r), tol=1e-9, max_iter=30,
                        max_cuts=10, path=path)
    t_path = time.perf_counter() - t0
    C = lefm_compliance(SPEC, D2, law(), nx, ny, GRID)
    curve = lefm_curve(GRID, C, G_IC, SPEC.width)
    return {"model": model, "path": path, "arr": path.arrays(), "n_load": n_load, "n_unload": n_unload, "C": C, "curve": curve,
            "le": SPEC.length / nx, "time": t_path}


@pytest.fixture(scope="module")
def medium() -> dict:
    return run_mesh("medium", unload=True)


def lefm_errors(run: dict) -> tuple[float, int, float]:
    a = run["arr"]
    n = run["n_load"]
    cv = run["curve"]
    d_start = float(cv["opening"][np.flatnonzero(np.isclose(cv["a"], A_WINDOW, rtol=0, atol=1e-12))[0]])
    win = (a["opening"][:n] >= d_start) & (a["opening"][:n] <= OPEN[-1])
    assert float(cv["opening"].max()) >= OPEN[-1]
    PL = np.interp(a["opening"][:n][win], cv["opening"], cv["load"])
    err = np.abs(a["load"][:n][win] - PL) / PL
    return float(err.max()), int(win.sum()), d_start


def at_opening(run: dict, value: float) -> int:
    o = run["arr"]["opening"][:run["n_load"]]
    hit = np.flatnonzero(o == value)
    assert len(hit) == 1
    return int(hit[0])


# --------------------------------------------------------------------------------------------------------- DC01
def split_q9(seed: int):
    sm = split_mesh(rectangle(4, 4, MM, MM, element="Q9"), 1, 0.5 * MM)
    return sm, perturb(sm.mesh, 0.05 * MM, seed=seed)


def iface(sm, mesh) -> InterfaceElements:
    return InterfaceElements(mesh, sm.minus_faces, sm.plus_faces, sm.minus_centroids, sm.plus_centroids)


def test_DC01_q9_interface_rigid_patch_tangent():
    print()
    lw = law()
    # (a) rigid motions
    sm, mesh = split_q9(11)
    it = iface(sm, mesh)
    assert it.minus_faces.shape[1] == 3
    cp = CohesiveProblem(mesh, D2, it, lw)
    X = mesh.points
    W = np.array([[0.0, 1e-4], [-1e-4, 0.0]])
    Kmax = float(abs(cp.Kb).max())
    for kind, uf in (("translation", np.tile([1e-6, 2e-6], (mesh.n_nodes, 1))), ("rotation", X @ W.T)):
        u = uf.reshape(-1)
        umax = float(np.abs(u).max())
        _, _, upd = it.assemble(lw, u, cp.state)
        s_rel = float(np.abs(it.separations(u)).max()) / umax
        t_rel = float(np.abs(upd.traction).max()) / (lw.K * umax)
        rel = float(np.abs(cp.residual(u)).max()) / (Kmax * umax)
        print(f"DC01 Q9 {kind}: |sep|/max|u| {s_rel:.1e}, |t|/(K max|u|) {t_rel:.1e}, f rel {rel:.1e}")
        assert s_rel <= 1e-14 and t_rel <= 1e-14 and rel <= 1e-12
    # (b) series patch
    sm, mesh = split_q9(12)
    it = iface(sm, mesh)
    cp = CohesiveProblem(mesh, D2, it, lw)
    P = mesh.points
    bot = np.flatnonzero(np.isclose(P[:, 1], 0.0))
    top = np.flatnonzero(np.isclose(P[:, 1], MM))
    corner = int(bot[np.argmin(P[bot, 0])])
    U = 0.5 * 3e-8
    dofs = np.concatenate([2 * bot + 1, [2 * corner], 2 * top + 1])
    vals = np.concatenate([np.zeros(len(bot) + 1), np.full(len(top), U)])
    o = np.argsort(dofs)
    r = cp.step((dofs[o], vals[o]), tol=1e-13)
    sig = U / (1 / lw.K + (1 - NU ** 2) * MM / E)
    et = float(np.abs(r.traction[:, 0] - sig).max() / sig)
    es = float(np.abs(r.traction[:, 1]).max() / sig)
    g = kn.geometry(mesh.ref, mesh.cell_points(), rule(mesh.ref.cell, 4))
    B = kn.strain_matrix(g.dNdx)
    eps = np.einsum("eqkj,ej->eqk", B, r.u[mesh.cell_dofs(2)])
    s = eps @ D2.T
    eb = max(float(np.abs(s[..., 1] - sig).max() / sig), float(np.abs(s[..., 0]).max() / sig),
             float(np.abs(s[..., 2]).max() / sig))
    er = abs(float(r.reactions[2 * top + 1].sum()) - sig * MM) / (sig * MM)
    print(f"DC01 Q9 series patch: t_n {et:.1e}, t_s {es:.1e}, bulk {eb:.1e}, top reaction {er:.1e}")
    assert et <= 1e-10 and es <= 1e-10 and eb <= 1e-10 and er <= 1e-10
    # (c) tangent vs FD at a softening state
    sm, mesh = split_q9(13)
    it = iface(sm, mesh)
    cp = CohesiveProblem(mesh, D2, it, lw)
    P = mesh.points
    bot = np.flatnonzero(np.isclose(P[:, 1], 0.0))
    top = np.flatnonzero(np.isclose(P[:, 1], MM))
    dofs = np.concatenate([(bot[:, None] * 2 + np.arange(2)).ravel(), (top[:, None] * 2 + np.arange(2)).ravel()])
    o = np.argsort(dofs)

    def vals_at(lam: float) -> np.ndarray:
        vt = np.zeros((len(top), 2))
        vt[:, 0], vt[:, 1] = 0.4 * lam, lam
        return np.concatenate([np.zeros(len(bot) * 2), vt.ravel()])[o]
    for lam in (3e-8, 3e-7, 6e-7):
        r = cp.step((dofs[o], vals_at(lam)), tol=1e-12)
    assert r.damage.max() > 0.0
    u_tr = 1.5 * r.u
    Kt = cp.tangent(u_tr)
    fx = np.zeros(cp.ndof, bool)
    fx[dofs] = True
    fr = np.flatnonzero(~fx)
    worst = 0.0
    for _ in range(4):
        v = np.zeros(cp.ndof)
        v[fr] = RNG.normal(size=len(fr))
        v /= np.linalg.norm(v)
        an = (Kt @ v)[fr]
        best = math.inf
        for h in (1e-3, 1e-4, 1e-5, 1e-6):
            hh = h * float(np.abs(u_tr).max())
            fd = (cp.residual(u_tr + hh * v) - cp.residual(u_tr - hh * v))[fr] / (2 * hh)
            best = min(best, float(np.linalg.norm(fd - an) / np.linalg.norm(an)))
        worst = max(worst, best)
    print(f"DC01 Q9 tangent vs FD {worst:.1e} (damage {r.damage.min():.3f}..{r.damage.max():.3f})")
    assert worst <= 1e-6


# --------------------------------------------------------------------------------------------------------- DC02
def test_DC02_compliance_mesh_convergence_and_beam_theory():
    a = np.array([21.0, 24.0, 30.0, 36.0]) * MM
    C = {k: lefm_compliance(SPEC, D2, law(), *MESHES[k], a) for k in MESHES}
    sbt = beam_theory_compliance(SPEC, a, EP)
    dfm = np.abs(C["fine"] - C["medium"])
    dmc = np.abs(C["medium"] - C["coarse"])
    ratio = C["fine"] / sbt
    print(f"\nDC02 C coarse {C['coarse']}\nDC02 C medium {C['medium']}\nDC02 C fine {C['fine']}\n"
          f"DC02 |f-m|/C_f {dfm / C['fine']}, |m-c|/C_f {dmc / C['fine']}\nDC02 C_f/C_SBT {ratio}")
    assert np.all(dfm <= dmc)
    assert float((dfm / C["fine"]).max()) <= 5e-3
    assert np.all((ratio >= 1.0) & (ratio <= 1.3)) and np.all(np.diff(ratio) < 0.0)


# --------------------------------------------------------------------------------------------------------- DC03
LIMIT = ("finding (ASM_Z3 Result): opening control stops at a limit point near Delta = 1.3797 mm on the medium mesh "
         "(post-peak, right after the first quadrature point separates): from the state at 1.36 mm, Newton with or "
         "without a residual line search converges up to 1.3796 mm and stalls at 1e-4 beyond, for any step size; the "
         "preregistration assumed no snap-back under opening control; path following is not implemented")


@pytest.mark.xfail(strict=True, reason=LIMIT + "; the propagation window (Delta >= 1.75 mm) is never reached; post hoc "
                   "DC03b below")
def test_DC03_load_displacement_against_lefm(medium):
    p, a, n = medium["path"], medium["arr"], medium["n_load"]
    cv = medium["curve"]
    i0 = int(np.flatnonzero(np.isclose(GRID, SPEC.a0, rtol=0, atol=1e-12))[0])
    C0 = float(medium["C"][i0])
    e_el = abs(a["load"][0] / a["opening"][0] * C0 - 1.0)
    err, nwin, d_start = lefm_errors(medium)
    PL0 = float(cv["load"][np.flatnonzero(np.isclose(cv["a"], SPEC.a0, rtol=0, atol=1e-12))[0]])
    growth = a["a_sep"][n - 1] - SPEC.a0
    print(f"\nDC03 medium: {n} accepted loading steps, cuts {sum(p.cuts[:len(OPEN)])}, max Newton "
          f"{max(p.iterations[:n])}, path time {medium['time']:.1f} s, rejected {p.rejected}")
    print(f"DC03 elastic slope vs 1/C(a0): {e_el:.1e}; peak P {a['load'][:n].max():.3f} N at "
          f"{a['opening'][:n][np.argmax(a['load'][:n])] / MM:.3f} mm; LEFM P(a0) {PL0:.3f} N at "
          f"{C0 * PL0 / MM:.3f} mm")
    print(f"DC03 propagation vs LEFM ({nwin} steps, Delta >= {d_start / MM:.3f} mm): max rel {err:.2e}; "
          f"P(3 mm) {a['load'][n - 1]:.3f} N; a_sep {a['a_sep'][n - 1] / MM:.3f} mm, a_dam "
          f"{a['a_dam'][n - 1] / MM:.3f} mm")
    assert p.rejected is None and len(p.cuts) >= len(OPEN)
    assert e_el <= 1e-8
    assert nwin > 0 and err <= 5e-2
    assert growth >= 5 * MM


# --------------------------------------------------------------------------------------------------------- DC04
@pytest.mark.xfail(strict=True, reason="test design (ASM_Z3 Result): the balance used the law's per-step dissipation "
                   "Y(delta_n+1) Delta d (backward Euler, documented in Z1 and first order in the step), which "
                   "overestimates the dissipation by 15 % at 1.36 mm (6.69e-3 J vs the exact 5.83e-3 J); with the exact "
                   "D(kappa) the balance is 7.8e-5; also normalised by W at the last reached opening (limit point); post "
                   "hoc DC04b below")
def test_DC04_energy_balance_and_dissipation_bracket(medium):
    a, n = medium["arr"], medium["n_load"]
    W = a["work"]
    bal = np.abs(W - (a["bulk_energy"] + a["interface_energy"] + a["dissipation"])) / W[n - 1]
    lo = G_IC * a["area_sep"] <= a["dissipation"] * (1 + 1e-9)
    hi = a["dissipation"] <= G_IC * a["area_dam"] * (1 + 1e-6)
    print(f"\nDC04 energy balance max {bal.max():.2e} (W(3 mm) {W[n - 1]:.4e} J); D(3 mm) {a['dissipation'][n - 1]:.4e} J,"
          f" G_Ic A_sep {G_IC * a['area_sep'][n - 1]:.4e} J, G_Ic A_dam {G_IC * a['area_dam'][n - 1]:.4e} J; "
          f"bracket violations {int((~lo).sum())} low, {int((~hi).sum())} high")
    assert bal.max() <= 1e-2
    assert np.all(lo) and np.all(hi)


# --------------------------------------------------------------------------------------------------------- DC05
@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="finding (ASM_Z3 Result): the coarse path also stops at a limit point (rejected "
                   "at 1.40 mm, asm_z3_slow_kosu.txt), so the mesh comparison cannot be made under opening control; "
                   "ASM_Z3b")
def test_DC05_mesh_sensitivity_process_zone_fine_lefm(medium):
    runs = {"coarse": run_mesh("coarse"), "medium": medium, "fine": run_mesh("fine")}
    pmax, p25, zone = {}, {}, {}
    for k, r in runs.items():
        a, n = r["arr"], r["n_load"]
        assert r["path"].rejected is None
        pmax[k] = float(a["load"][:n].max())
        i = at_opening(r, OPEN[124])
        p25[k] = float(a["load"][i])
        zone[k] = float(a["a_dam"][i] - a["a_sep"][i]) / r["le"]
        print(f"\nDC05 {k}: P_max {pmax[k]:.4f} N, P(2.5 mm) {p25[k]:.4f} N, process zone {zone[k]:.1f} elements, "
              f"cuts {sum(r['path'].cuts)}, path time {r['time']:.1f} s")
    err, nwin, _ = lefm_errors(runs["fine"])
    print(f"DC05 fine vs LEFM ({nwin} steps): max rel {err:.2e}")
    for q in (pmax, p25):
        fm, mc = abs(q["fine"] - q["medium"]), abs(q["medium"] - q["coarse"])
        print(f"DC05 |f-m|/P_f {fm / q['fine']:.2e}, |m-c|/P_f {mc / q['fine']:.2e}")
        assert fm <= mc and fm / q["fine"] <= 1e-2
    assert zone["medium"] >= 3 and zone["fine"] >= 3
    assert err <= 5e-2


# --------------------------------------------------------------------------------------------------------- DC06
@pytest.mark.xfail(strict=True, reason=LIMIT + "; the unloading from 3 mm is never reached; post hoc DC06b below "
                   "unloads from the last reached opening")
def test_DC06_unload_reload_monotone_crack_refusals(medium):
    a, n = medium["arr"], medium["n_load"]
    p = medium["path"]
    assert p.rejected is None
    o = a["opening"]
    iu = np.arange(n, medium["n_unload"])
    ir = np.arange(medium["n_unload"], len(o))
    assert len(iu) >= len(UNLOAD) and len(ir) >= len(RELOAD) and o[iu[-1]] == UNLOAD[-1] and o[-1] == OPEN[-1]
    k3 = a["load"][n - 1] / o[n - 1]
    e_sec = float(np.abs(a["load"][iu] / o[iu] / k3 - 1.0).max())
    dD = float(np.abs(a["dissipation"][n:] - a["dissipation"][n - 1]).max())
    same_a = bool(np.all(a["a_sep"][n:] == a["a_sep"][n - 1]) and np.all(a["a_dam"][n:] == a["a_dam"][n - 1]))
    e_re = abs(a["load"][ir[-1]] / a["load"][n - 1] - 1.0)
    mono = bool(np.all(np.diff(a["a_sep"][:n]) >= 0) and np.all(np.diff(a["a_dam"][:n]) >= 0))
    print(f"\nDC06 unload secant {e_sec:.1e}; |dD| {dD:.1e} J (D {a['dissipation'][n - 1]:.3e} J); a unchanged {same_a};"
          f" reload P {e_re:.1e}; crack monotone {mono}")
    assert e_sec <= 1e-6 and dD <= 1e-12 * a["dissipation"][n - 1] and same_a
    assert e_re <= 1e-6 and mono
    with pytest.raises(ValueError):
        dcb_model(SPEC, D2, law(), 80, 2, crack=21.3 * MM)
    with pytest.raises(ValueError):
        dcb_model(SPEC, D2, law(), 80, 1, element="Q4")
    with pytest.raises(ValueError):
        lefm_curve(np.array([1.0, 2.0, 4.0]) * MM, np.array([1.0, 2.0, 3.0]), G_IC, SPEC.width)


# --------------------------------------------------------------------------------------------- post hoc (Result)
def test_DC03b_posthoc_elastic_slope_peak_and_limit_point(medium):
    """Post hoc (ASM_Z3 Result): DC03(b) unchanged on the reached part of the path; the peak, the LEFM load at a0 and
    the limit opening are recorded."""
    p, a, n = medium["path"], medium["arr"], medium["n_load"]
    cv = medium["curve"]
    i0 = int(np.flatnonzero(np.isclose(GRID, SPEC.a0, rtol=0, atol=1e-12))[0])
    C0 = float(medium["C"][i0])
    e_el = abs(a["load"][0] / a["opening"][0] * C0 - 1.0)
    PL0 = float(cv["load"][np.flatnonzero(np.isclose(cv["a"], SPEC.a0, rtol=0, atol=1e-12))[0]])
    ip = int(np.argmax(a["load"][:n]))
    print(f"\nDC03b medium: {n} accepted loading steps, rejected at {p.rejected}, last reached "
          f"{a['opening'][n - 1] / MM:.5f} mm (P {a['load'][n - 1]:.3f} N), rejections per opening "
          f"{p.cuts[:n][-3:]}, max Newton {max(p.iterations[:n])}, path time {medium['time']:.1f} s")
    print(f"DC03b elastic slope vs 1/C(a0): {e_el:.1e}; peak P {a['load'][ip]:.3f} N at {a['opening'][ip] / MM:.3f} mm"
          f"; LEFM P(a0) {PL0:.3f} N at {C0 * PL0 / MM:.3f} mm; a_sep {a['a_sep'][n - 1] / MM:.3f} mm, a_dam "
          f"{a['a_dam'][n - 1] / MM:.3f} mm")
    assert e_el <= 1e-8


def test_DC04b_posthoc_energy_with_exact_dissipation(medium):
    """Post hoc (ASM_Z3 Result): DC04 with the exact cumulative dissipation D(kappa) of the committed state, over the
    reached path including the unloading and reloading; thresholds unchanged; the far support reaction is recorded
    and bounded."""
    a, n = medium["arr"], medium["n_load"]
    W = a["work"]
    De = a["dissipation_exact"]
    bal = np.abs(W - (a["bulk_energy"] + a["interface_energy"] + De)) / W[n - 1]
    lo = G_IC * a["area_sep"] <= De * (1 + 1e-9)
    hi = De <= G_IC * a["area_dam"] * (1 + 1e-6)
    far = max(abs(r[3]) for r in medium["path"].reactions) / float(np.abs(a["load"]).max())
    print(f"\nDC04b energy balance (exact D) max {bal.max():.2e}; D_exact {De[n - 1]:.4e} J vs law sum "
          f"{a['dissipation'][n - 1]:.4e} J at the last reached opening; bracket violations {int((~lo).sum())} low, "
          f"{int((~hi).sum())} high; far support |R|/P_max {far:.1e}")
    assert bal.max() <= 1e-2 and np.all(lo) and np.all(hi) and far <= 1e-8


@pytest.mark.xfail(strict=True, reason="test design (ASM_Z3 Result, run 3): the |dD| <= 1e-12 D bound was copied from "
                   "DC06, but the final reload step returns to Delta_r only to the Newton tolerance (1e-9), so kappa "
                   "exceeds its committed value by roundoff at a few points: dD = 3.4e-14 J = 4.8e-12 D at that step "
                   "(0 exactly during the unloading); every other line passed; post hoc DC06c below")
def test_DC06b_posthoc_unload_reload_from_reached_opening_refusals(medium):
    """Post hoc (ASM_Z3 Result): DC06 with the unloading from the last reached opening Delta_r to Delta_r/2 and back;
    thresholds unchanged."""
    a, n = medium["arr"], medium["n_load"]
    o = a["opening"]
    iu = np.arange(n, medium["n_unload"])
    ir = np.arange(medium["n_unload"], len(o))
    assert len(iu) >= 15 and len(ir) >= 15 and o[-1] == o[n - 1]
    k_r = a["load"][n - 1] / o[n - 1]
    e_sec = float(np.abs(a["load"][iu] / o[iu] / k_r - 1.0).max())
    dD = max(float(np.abs(a["dissipation"][n:] - a["dissipation"][n - 1]).max()),
             float(np.abs(a["dissipation_exact"][n:] - a["dissipation_exact"][n - 1]).max()))
    same_a = bool(np.all(a["a_sep"][n:] == a["a_sep"][n - 1]) and np.all(a["a_dam"][n:] == a["a_dam"][n - 1]))
    e_re = abs(a["load"][-1] / a["load"][n - 1] - 1.0)
    mono = bool(np.all(np.diff(a["a_sep"][:n]) >= 0) and np.all(np.diff(a["a_dam"][:n]) >= 0))
    print(f"\nDC06b from {o[n - 1] / MM:.5f} mm: unload secant {e_sec:.1e}; |dD| {dD:.1e} J; a unchanged {same_a}; "
          f"reload P {e_re:.1e}; crack monotone {mono}")
    assert e_sec <= 1e-6 and dD <= 1e-12 * a["dissipation_exact"][n - 1] and same_a
    assert e_re <= 1e-6 and mono
    with pytest.raises(ValueError):
        dcb_model(SPEC, D2, law(), 80, 2, crack=21.3 * MM)
    with pytest.raises(ValueError):
        dcb_model(SPEC, D2, law(), 80, 1, element="Q4")
    with pytest.raises(ValueError):
        lefm_curve(np.array([1.0, 2.0, 4.0]) * MM, np.array([1.0, 2.0, 3.0]), G_IC, SPEC.width)


def test_DC06c_posthoc_unload_exact_reload_to_newton_tolerance(medium):
    """Post hoc (ASM_Z3 Result, run 3): DC06b with the dissipation bound split: no change at all during the unloading
    (bitwise), and |dD| <= 1e-9 D over the reloading (the Newton tolerance); every other threshold unchanged."""
    a, n, nu = medium["arr"], medium["n_load"], medium["n_unload"]
    o = a["opening"]
    iu = np.arange(n, nu)
    assert len(iu) >= 15 and len(o) - nu >= 15 and o[-1] == o[n - 1]
    k_r = a["load"][n - 1] / o[n - 1]
    e_sec = float(np.abs(a["load"][iu] / o[iu] / k_r - 1.0).max())
    unl = bool(np.all(a["dissipation"][n:nu] == a["dissipation"][n - 1])
               and np.all(a["dissipation_exact"][n:nu] == a["dissipation_exact"][n - 1]))
    dD = max(float(np.abs(a["dissipation"][nu:] - a["dissipation"][n - 1]).max()),
             float(np.abs(a["dissipation_exact"][nu:] - a["dissipation_exact"][n - 1]).max()))
    same_a = bool(np.all(a["a_sep"][n:] == a["a_sep"][n - 1]) and np.all(a["a_dam"][n:] == a["a_dam"][n - 1]))
    e_re = abs(a["load"][-1] / a["load"][n - 1] - 1.0)
    mono = bool(np.all(np.diff(a["a_sep"][:n]) >= 0) and np.all(np.diff(a["a_dam"][:n]) >= 0))
    print(f"\nDC06c from {o[n - 1] / MM:.5f} mm: unload secant {e_sec:.1e}; dissipation unchanged while unloading "
          f"{unl}; reload |dD|/D {dD / a['dissipation_exact'][n - 1]:.1e}; a unchanged {same_a}; reload P {e_re:.1e}; "
          f"crack monotone {mono}")
    assert e_sec <= 1e-6 and unl and dD <= 1e-9 * a["dissipation_exact"][n - 1] and same_a
    assert e_re <= 1e-6 and mono
    with pytest.raises(ValueError):
        dcb_model(SPEC, D2, law(), 80, 2, crack=21.3 * MM)
    with pytest.raises(ValueError):
        dcb_model(SPEC, D2, law(), 80, 1, element="Q4")
    with pytest.raises(ValueError):
        lefm_curve(np.array([1.0, 2.0, 4.0]) * MM, np.array([1.0, 2.0, 3.0]), G_IC, SPEC.width)
