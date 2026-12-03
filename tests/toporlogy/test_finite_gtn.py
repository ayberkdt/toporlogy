"""ASM D2b slice: finite-strain GTN by the Hencky exponential map (preregistration
docs/foundations/prereg/ASM_D2b_finite_gtn.md; check IDs DF01–DF07)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import brentq

from toporlogy.core.constitutive import InadmissibleState, MaterialRequest, TimeStep
from toporlogy.core.finite_plasticity import FiniteGTNHencky, FiniteJ2Hencky
from toporlogy.core.porous_plasticity import GTN
from toporlogy.fem.mesh.history import HistoryProblem
from toporlogy.fem.mesh.mesh import box

E, NU = 200e9, 0.3
KB, GS = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
S0, HL = 300e6, 1e9
Q1, Q2, Q3 = 1.5, 1.0, 2.25
TOL = 1e-14
REQ = MaterialRequest(tangent=True, energy=True)
EYE = np.eye(3)


def fgtn(f0, H=HL):
    return FiniteGTNHencky(KB, GS, S0, Q1, Q2, Q3, f0, hardening=H, local_tol=TOL)


def sgtn(f0, H=HL):
    return GTN(KB, GS, S0, Q1, Q2, Q3, f0, hardening=H, local_tol=TOL)


def rot(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    W = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return expm(angle * W)


def lin_path(waypoints, sub):
    out = []
    for a, b in zip(waypoints[:-1], waypoints[1:], strict=True):
        out += [a + (b - a) * (k / sub) for k in range(1, sub + 1)]
    return out


def run(model, Fs, state=None):
    state = state if state is not None else model.initial_state(1)
    ups, states = [], [state]
    for F in Fs:
        u = model.update(np.asarray(F)[None], state, REQ)
        state = {k: np.array(v) for k, v in u.trial_state.items()}
        ups.append(u)
        states.append(state)
    return ups, states


F1W = np.diag([1.08, 0.97, 0.97])
F2W = F1W @ (EYE + 0.15 * np.outer([1, 0, 0], [0, 1, 0]))
F3W = rot([1, 2, 3], 0.5) @ np.diag([0.95, 1.03, 1.02])
NONPROP = lin_path([EYE, F1W, F2W, F3W], 30)


# --------------------------------------------------------------------------------------------------------- DF01
def test_DF01_zero_porosity_equals_finite_j2():
    ug, sg = run(fgtn(0.0), NONPROP)
    uj, sj = run(FiniteJ2Hencky(KB, GS, S0, HL, local_tol=1e-14), NONPROP)
    pm = max(float(np.abs(u.stress).max()) for u in uj)
    e_P = max(float(np.abs(a.stress - b.stress).max()) for a, b in zip(ug, uj, strict=True)) / pm
    e_F = max(float(np.abs(a["Fp"] - b["Fp"]).max()) for a, b in zip(sg, sj, strict=True))
    e_p = max(abs(float(a["p"][0] - b["p"][0])) for a, b in zip(sg, sj, strict=True)) / float(sj[-1]["p"][0])
    am = float(np.abs(uj[0].tangent).max())
    e_A = max(float(np.abs(a.tangent - b.tangent).max()) for a, b in zip(ug, uj, strict=True)) / am
    f_max = max(float(np.abs(s["porosity"]).max()) for s in sg)
    dj = max(abs(float(np.linalg.det(s["Fp"][0])) - 1.0) for s in sg)
    npl = int(sum(u.diagnostics["plastic"][0] for u in ug))
    print(f"\nDF01 f0 = 0 against FiniteJ2Hencky, {len(NONPROP)} steps, {npl} plastic: P {e_P:.1e}, Fp {e_F:.1e}, p "
          f"{e_p:.1e}, tangent {e_A:.1e}; max f {f_max:.1e}; max |det Fp - 1| {dj:.1e}")
    assert npl > 0 and e_P <= 1e-10 and e_F <= 1e-10 and e_p <= 1e-10 and e_A <= 1e-8
    assert f_max == 0.0 and dj <= 1e-12


# --------------------------------------------------------------------------------------------------------- DF02
def test_DF02_finite_hydrostatic_expansion_equals_small_strain_gtn_in_log_strain():
    f0 = 0.01
    ey = 2 * S0 / (3 * Q2) * math.acosh((1 + Q3 * f0 * f0) / (2 * Q1 * f0)) / KB
    ev = np.linspace(0.0, ey + 0.1, 101)[1:]
    ug, sg = run(fgtn(f0, H=0.0), [math.exp(v / 3) * EYE for v in ev])
    small = sgtn(f0, H=0.0)
    st = small.initial_state(1)
    e_t = e_f = e_det = 0.0
    prod = 1.0
    for v, u, s in zip(ev, ug, sg[1:], strict=True):
        us = small.update(np.array([v / 3 * EYE]), st, REQ)
        st = {k: np.array(x) for k, x in us.trial_state.items()}
        tau = u.diagnostics["kirchhoff"][0]
        e_t = max(e_t, float(np.abs(tau - us.stress[0]).max()) / abs(float(us.stress[0, 0, 0])))
        e_f = max(e_f, abs(float(s["porosity"][0]) - float(st["porosity"][0])) / float(st["porosity"][0]))
        prod *= math.exp(float(u.diagnostics["delta_ev"][0]))
        e_det = max(e_det, abs(float(np.linalg.det(s["Fp"][0])) / prod - 1.0))
    f_end = float(sg[-1]["porosity"][0])
    gap = (1 - f0) / (1 - f_end) - float(np.linalg.det(sg[-1]["Fp"][0]))
    print(f"\nDF02 F = lambda I to ln J = eps_v,y + 0.1 ({len(ev)} steps): Kirchhoff vs small-strain GTN in log strain "
          f"{e_t:.1e}; porosity {e_f:.1e}; det Fp vs prod exp(delta e_v) {e_det:.1e}; f end {f_end:.6f}; recorded: "
          f"(1 - f0)/(1 - f) - det Fp = {gap:.3e} (backward Euler growth against the exponential map)")
    assert e_t <= 1e-12 and e_f <= 1e-12 and e_det <= 1e-12


# --------------------------------------------------------------------------------------------------------- DF03
def test_DF03_coaxial_path_equals_small_strain_gtn_in_log_strain():
    f0 = 0.02
    W = [np.zeros(3), np.array([0.03, -0.01, -0.01]), np.array([0.06, 0.02, 0.0]), np.array([-0.02, 0.0, 0.01])]
    logs = lin_path(W, 30)
    ug, sg = run(fgtn(f0), [np.diag(np.exp(e)) for e in logs])
    small = sgtn(f0)
    us_, ss_ = run(small, [np.diag(e) for e in logs])
    sm = max(float(np.abs(u.stress).max()) for u in us_)
    e_t = max(float(np.abs(a.diagnostics["kirchhoff"] - b.stress).max()) for a, b in zip(ug, us_, strict=True)) / sm
    e_f = max(abs(float(a["porosity"][0] - b["porosity"][0])) for a, b in zip(sg, ss_, strict=True))
    e_a = max(abs(float(a["p"][0] - b["alpha"][0])) for a, b in zip(sg, ss_, strict=True)) / float(ss_[-1]["alpha"][0])
    npl = int(sum(u.diagnostics["plastic"][0] for u in ug))
    print(f"\nDF03 coaxial log-strain path, {len(logs)} steps, {npl} plastic: Kirchhoff vs small-strain sigma {e_t:.1e}; "
          f"porosity {e_f:.1e}; ebar {e_a:.1e}; f range [{min(float(s['porosity'][0]) for s in sg):.6f}, "
          f"{max(float(s['porosity'][0]) for s in sg):.6f}]")
    assert npl > 0 and e_t <= 1e-10 and e_f <= 1e-12 and e_a <= 1e-10


# --------------------------------------------------------------------------------------------------------- DF04
def test_DF04_superposed_rotation_objectivity():
    m = fgtn(0.02)
    Qs = [rot([0.3, -1.0, 0.5], 0.03 * k) for k in range(1, len(NONPROP) + 1)]
    ua, sa = run(m, NONPROP)
    ub, sb = run(m, [Q @ F for Q, F in zip(Qs, NONPROP, strict=True)])
    pm = max(float(np.abs(u.stress).max()) for u in ua)
    e_P = max(float(np.abs(Q @ a.stress[0] - b.stress[0]).max()) for Q, a, b in zip(Qs, ua, ub, strict=True)) / pm
    e_s = max(max(float(np.abs(a[k] - b[k]).max()) for k in ("Fp", "porosity")) for a, b in zip(sa, sb, strict=True))
    e_p = max(abs(float(a["p"][0] - b["p"][0])) for a, b in zip(sa, sb, strict=True)) / float(sa[-1]["p"][0])
    print(f"\nDF04 superposed rotation (up to {0.03 * len(NONPROP):.1f} rad): P - Q P {e_P:.1e}; Fp and porosity "
          f"{e_s:.1e}; p {e_p:.1e}")
    assert e_P <= 1e-12 and e_s <= 1e-12 and e_p <= 1e-12


# --------------------------------------------------------------------------------------------------------- DF05
def fd_A(m, F, st, h=1e-7):
    A = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for L in range(3):
            d = np.zeros((3, 3))
            d[k, L] = h
            A[:, :, k, L] = (m.update((F + d)[None], st, REQ).stress[0]
                             - m.update((F - d)[None], st, REQ).stress[0]) / (2 * h)
    return A


@pytest.mark.parametrize("case", ["plastic_f0.02", "plastic_f0.05", "elastic"])
def test_DF05_tangent_against_finite_differences(case):
    if case == "elastic":
        m, Fs = fgtn(0.02), [EYE + 1e-4 * np.array([[1.0, 0.5, 0], [0.2, -0.3, 0], [0, 0.1, 0.2]])]
    else:
        m, Fs = fgtn(float(case.split("f0")[1])), NONPROP[:60]
    _, sts = run(m, Fs[:-1])
    u = m.update(Fs[-1][None], sts[-1], REQ)
    A = u.tangent[0]
    e = float(np.abs(A - fd_A(m, Fs[-1], sts[-1])).max() / np.abs(A).max())
    print(f"\nDF05 {case}: plastic {u.diagnostics['plastic'][0]:.0f}, f {float(u.trial_state['porosity'][0]):.6f}; "
          f"|A - A_fd| / max|A| {e:.1e}")
    assert u.diagnostics["plastic"][0] == (0.0 if case == "elastic" else 1.0)
    assert e <= 1e-6


# --------------------------------------------------------------------------------------------------------- DF06
def test_DF06_consistency_plastic_volume_change_and_refusals():
    m = fgtn(0.02)
    ups, sts = run(m, NONPROP)
    e_phi = e_det = 0.0
    neg = 0
    for u, s0_, s1 in zip(ups, sts[:-1], sts[1:], strict=True):
        if u.diagnostics["plastic"][0] == 0.0:
            continue
        tau = u.diagnostics["kirchhoff"][0]
        f, eb = float(s1["porosity"][0]), float(s1["p"][0])
        sf = S0 + HL * eb
        sm = float(np.trace(tau)) / 3
        sd = tau - sm * EYE
        q = math.sqrt(1.5 * float(np.sum(sd * sd)))
        ph = (q / sf) ** 2 + 2 * Q1 * f * math.cosh(1.5 * Q2 * sm / sf) - (1 + Q3 * f * f)
        e_phi = max(e_phi, abs(ph))
        a = float(u.diagnostics["delta_ev"][0])
        e_det = max(e_det, abs(float(np.linalg.det(s1["Fp"][0]) / np.linalg.det(s0_["Fp"][0])) / math.exp(a) - 1.0))
        wp = sm * a + q * float(u.diagnostics["delta_eq"][0])
        neg += int(eb < float(s0_["p"][0])) + int(wp < 0.0)
    st = sts[40]
    keep = {k: v.copy() for k, v in st.items()}
    m.update(NONPROP[41][None], st, REQ)
    unchanged = all(np.array_equal(keep[k], st[k]) for k in st)
    print(f"\nDF06 max |Phi(tau)| {e_phi:.1e}; det Fp_n+1 / det Fp_n vs exp(delta e_v) {e_det:.1e}; negative delta ebar "
          f"or plastic work {neg}; committed state unchanged {unchanged}; det Fp end "
          f"{float(np.linalg.det(sts[-1]['Fp'][0])):.6f}")
    assert e_phi <= 1e-12 and e_det <= 1e-12 and neg == 0 and unchanged
    with pytest.raises(InadmissibleState):
        m.update(np.diag([1.0, 1.0, -1.0])[None], m.initial_state(1), REQ)
    bad = dict(m.initial_state(1))
    bad["porosity"] = np.array([0.9])
    with pytest.raises(ValueError):
        m.update(F1W[None], bad, REQ)
    with pytest.raises(ValueError):
        FiniteGTNHencky(KB, GS, S0, 0.0, Q2, Q3, 0.01)


# --------------------------------------------------------------------------------------------------------- DF07
@pytest.mark.xfail(strict=True, reason="ASM D2b run 1, pre-registered check failed (test design): the reference "
                   "brentq call used rtol = 4e-16, below scipy's minimum 4 eps = 8.9e-16, so it raised ValueError "
                   "before any comparison; post hoc DF07b uses rtol = 1e-15 with the same thresholds")
def test_DF07_homogeneous_fe_uniaxial_bar_against_stress_controlled_material_point():
    fe_bar("DF07", 4e-16)


@pytest.mark.xfail(strict=True, reason="ASM D2b run 3, pre-registered check failed (test design): the fixed brentq "
                   "bracket end lateral stretch 0.95 asks the model for a 5 % lateral strain jump from the committed "
                   "reference state, where the GTN local solve does not converge (ReturnMappingFailure in the "
                   "reference, not in the FE); post hoc DF07c brackets around the previous lateral stretch")
def test_DF07b_post_hoc_fe_bar_with_a_valid_brentq_tolerance():
    """Post hoc (ASM D2b run 1): DF07 with rtol = 1e-15 in the reference brentq; thresholds as preregistered."""
    fe_bar("DF07b", 1e-15)


def test_DF07c_post_hoc_fe_bar_with_a_local_bracket():
    """Post hoc (ASM D2b run 3): DF07b with the reference bracket [lt_prev - 0.005, lt_prev + 1e-9] (each axial step
    is 0.002 in log strain); thresholds as preregistered."""
    fe_bar("DF07c", 1e-15, local=True)


def fe_bar(label: str, rtol: float, local: bool = False) -> None:
    L = 2.0
    mesh = box(2, 1, 1, L, 1.0, 1.0)
    m = fgtn(0.02)
    hp = HistoryProblem(mesh, m)
    P = mesh.points
    sup = sorted(3 * n + c for c in range(3) for n in np.flatnonzero(np.isclose(P[:, c], 0.0)))
    rx = [3 * n for n in np.flatnonzero(np.isclose(P[:, 0], L))]
    top = int(np.flatnonzero(np.isclose(P[:, 0], L) & np.isclose(P[:, 1], 1.0) & np.isclose(P[:, 2], 1.0))[0])
    ref = m.initial_state(1)
    lt = 1.0
    worst = e_lt = e_f = 0.0
    lams = np.exp(np.linspace(0.0, 0.05, 26)[1:])
    for k, lam in enumerate(lams):
        dofs = np.array(sup + rx, np.int64)
        vals = np.concatenate([np.zeros(len(sup)), np.full(len(rx), L * (lam - 1.0))])
        o = np.argsort(dofs)
        r = hp.step(TimeStep(float(k), 1.0), prescribed=(dofs[o], vals[o]), tol=1e-11)

        def lateral(lt, lam=lam, ref=ref):
            return float(m.update(np.diag([lam, lt, lt])[None], ref, REQ).diagnostics["kirchhoff"][0, 1, 1])

        lo, hi = (lt - 0.005, lt + 1e-9) if local else (0.95, 1.0 + 1e-9)
        lt = brentq(lateral, lo, hi, xtol=1e-16, rtol=rtol)
        u_ref = m.update(np.diag([lam, lt, lt])[None], ref, REQ)
        ref = {kk: np.array(v) for kk, v in u_ref.trial_state.items()}
        t11 = float(u_ref.diagnostics["kirchhoff"][0, 0, 0])
        S = r.stress.reshape(-1, 6)
        worst = max(worst, float(np.abs(lam * lam * S[:, 0] - t11).max()) / S0,
                    float(np.abs(S[:, 1:]).max()) * lam / S0)
        e_lt = max(e_lt, abs(1.0 + float(r.u[3 * top + 1]) - lt) / lt)
        e_f = max(e_f, float(np.abs(np.asarray(hp.store.committed["porosity"]) - float(ref["porosity"][0])).max()))
    print(f"\n{label} FE bar (H8 2 x 1 x 1, rollers), 25 steps to ln lambda = 0.05: tau11 and |S_other| vs stress-controlled "
          f"material point {worst:.1e} sigma_0; lateral stretch {e_lt:.1e}; porosity {e_f:.1e} (f end "
          f"{float(ref['porosity'][0]):.6f}, tau11 end {t11 / 1e6:.3f} MPa)")
    assert worst <= 1e-8 and e_lt <= 1e-10 and e_f <= 1e-10
